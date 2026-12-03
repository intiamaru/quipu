/**
 * quipu TypeScript SDK. Talks to the quipu SQL API directly over `pg`: no server needed.
 *
 *   const q = new Quipu({ connectionString, tenant: "acme", embedder, llm });
 *   const g = await q.createGraph("support", { ontology });
 *   await g.add([{ externalId: "kb-1", text: "..." }]);
 *   const hits = await g.retrieve("How do I reset my password?");
 */
import pg from "pg";
import { readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export type Kind = "passage" | "query" | "entity" | "fact";

export interface Embedder {
  dim: number;
  embed(texts: string[], kind?: Kind): Promise<number[][]>;
}

export interface LLM {
  complete(prompt: string, opts?: { system?: string; maxTokens?: number }): Promise<string>;
}

export interface Ontology {
  mode?: "open" | "strict";
  entities?: { name: string; description?: string; properties?: Record<string, PropertySpec> }[];
  relations?: {
    name: string; description?: string; source?: string[]; target?: string[];
    properties?: Record<string, PropertySpec>; symmetric?: boolean;
  }[];
}

export interface PropertySpec {
  type?: "string" | "number" | "integer" | "boolean" | "array" | "object";
  required?: boolean;
  enum?: unknown[];
}

export interface EntityIn { name: string; type?: string; description?: string; properties?: Record<string, unknown>; embedding?: number[] }
export interface RelationIn {
  source: string; target: string; type?: string; fact?: string; source_type?: string; target_type?: string;
  properties?: Record<string, unknown>; embedding?: number[]; weight?: number;
  valid_from?: string; valid_to?: string; exclusive?: boolean;
}
export interface ChunkIn { content: string; embedding?: number[]; metadata?: Record<string, unknown>; entities?: EntityIn[]; relations?: RelationIn[] }
export interface DocumentPayload { external_id: string; title?: string; metadata?: Record<string, unknown>; chunks: ChunkIn[] }
export interface DocumentIn { externalId: string; text?: string; chunks?: string[]; title?: string; metadata?: Record<string, unknown> }

export interface Hit {
  chunkId: number; documentId: number; externalId: string; title: string | null;
  content: string; score: number; rank: number; signals: Record<string, unknown>;
}

export interface RetrieveOptions {
  k?: number;
  mode?: "graph" | "hybrid" | "dense" | "lexical";
  factK?: number; linkK?: number; passageWeight?: number; seedPool?: number; damping?: number;
  hops?: number; maxNodes?: number; lexical?: boolean; fuse?: boolean; asOf?: string | Date;
  entities?: string[]; factIds?: number[];
  /** Ask the LLM which retrieved facts matter before seeding PageRank. */
  rerankFacts?: boolean;
}

const vec = (v?: number[] | null) => (v ? `[${v.join(",")}]` : null);

// ---------------------------------------------------------------------------
// Extraction (same prompt and format as the Python SDK)
// ---------------------------------------------------------------------------
const SYSTEM = "You build knowledge graphs from text. You extract every named entity and every factual relation, so that multi-hop questions can later be answered by walking the graph.";
const COMPACT_PROMPT = `Extract a knowledge graph from each passage below.

Rules:
- Entities: every person, organization, place, work (book, film, song, album...), event, product,
  date or year, number with a unit, and key concept. Use the most complete name in the passage.
  Resolve pronouns to names.
- Relations: subject | predicate | object triples between entity names from your list.
  Predicates are short snake_case verbs (born_in, directed, member_of, released_in).
  Cover every fact in the passage, including dates and numbers.
{ontology}
Output format, nothing else (no JSON, no commentary):
#<passage id>
E: <entity name> | <EntityType>
R: <subject> | <predicate> | <object>

Passages:
{passages}`;

function ontologyBlock(o?: Ontology): string {
  if (!o || (!o.entities?.length && !o.relations?.length)) return "";
  const strict = o.mode === "strict";
  const lines = ["", `Ontology (${strict ? "use ONLY these types" : "prefer these types; add new ones only when nothing fits"}):`];
  for (const e of o.entities ?? []) lines.push(`- entity ${e.name}${e.description ? `: ${e.description}` : ""}`);
  for (const r of o.relations ?? [])
    lines.push(`- relation ${r.name}: ${(r.source ?? []).join("|") || "any"} -> ${(r.target ?? []).join("|") || "any"}${r.description ? ` (${r.description})` : ""}`);
  return lines.join("\n") + "\n";
}

export function cleanType(t: string | undefined, dflt: string): string {
  let s = (t ?? "").trim().replace(/[^A-Za-z0-9_]+/g, "_").replace(/^_+|_+$/g, "");
  if (!s) return dflt;
  if (/^\d/.test(s)) s = "_" + s;
  return s.slice(0, 64);
}

export interface Extraction { entities: EntityIn[]; relations: RelationIn[] }

export function parseCompact(reply: string, n: number): Extraction[] {
  const out: Extraction[] = Array.from({ length: n }, () => ({ entities: [], relations: [] }));
  let cur = -1;
  for (const raw of reply.split("\n")) {
    const line = raw.trim().replace(/^`+|`+$/g, "");
    if (line.startsWith("#")) {
      const i = parseInt(line.slice(1).replace(/[\[\]:]/g, "").trim(), 10);
      cur = Number.isInteger(i) && i >= 0 && i < n ? i : -1;
      continue;
    }
    if (cur < 0 || !line.includes(":")) continue;
    const idx = line.indexOf(":");
    const tag = line.slice(0, idx).trim().toUpperCase();
    const parts = line.slice(idx + 1).split("|").map((x) => x.trim());
    if (tag === "E" && parts[0]) {
      let type = cleanType(parts[1], "Entity");
      if (type === type.toLowerCase() || type === type.toUpperCase()) type = type[0].toUpperCase() + type.slice(1).toLowerCase();
      if (!out[cur].entities.some((e) => e.name.toLowerCase() === parts[0].toLowerCase()))
        out[cur].entities.push({ name: parts[0].slice(0, 300), type });
    } else if (tag === "R" && parts.length >= 3 && parts[0] && parts[2]) {
      const [s, p] = parts;
      const o = parts.slice(2).join(" | ");
      if (s.toLowerCase() === o.toLowerCase()) continue;
      const type = cleanType(p, "related_to").toLowerCase();
      out[cur].relations.push({ source: s, type, target: o, fact: `${s} ${type.replace(/_/g, " ")} ${o}` });
    }
  }
  for (const ex of out) {
    const types = new Map(ex.entities.map((e) => [e.name.toLowerCase(), e.type!]));
    for (const r of ex.relations) {
      for (const side of ["source", "target"] as const) {
        const key = r[side].toLowerCase();
        if (!types.has(key)) {
          ex.entities.push({ name: r[side], type: "Entity" });
          types.set(key, "Entity");
        }
        r[`${side}_type`] = types.get(key);
      }
    }
  }
  return out;
}

export async function extract(llm: LLM, passages: string[], ontology?: Ontology): Promise<Extraction[]> {
  const block = passages.map((p, i) => `#${i}\n${p}`).join("\n\n");
  const reply = await llm.complete(COMPACT_PROMPT.replace("{ontology}", ontologyBlock(ontology)).replace("{passages}", block),
    { system: SYSTEM, maxTokens: 8000 });
  return parseCompact(reply, passages.length);
}

export function chunkText(text: string, maxChars = 1500): string[] {
  const paras = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const pieces: string[] = [];
  for (const p of paras) {
    if (p.length <= maxChars) { pieces.push(p); continue; }
    let buf = "";
    for (const s of p.split(/(?<=[.!?])\s+/)) {
      if (buf && buf.length + s.length + 1 > maxChars) { pieces.push(buf); buf = ""; }
      buf = (buf + " " + s).trim();
    }
    if (buf) pieces.push(buf);
  }
  const chunks: string[] = [];
  let buf = "";
  for (const p of pieces) {
    if (buf && buf.length + p.length + 2 > maxChars) { chunks.push(buf); buf = ""; }
    buf = buf ? `${buf}\n\n${p}` : p;
  }
  if (buf) chunks.push(buf);
  return chunks;
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------
export interface QuipuOptions {
  connectionString?: string;
  pool?: pg.Pool;
  tenant: string;
  embedder?: Embedder;
  llm?: LLM;
}

export class Quipu {
  readonly pool: pg.Pool;
  readonly tenant: string;
  embedder?: Embedder;
  llm?: LLM;

  constructor(opts: QuipuOptions) {
    this.pool = opts.pool ?? new pg.Pool({ connectionString: opts.connectionString });
    this.tenant = opts.tenant;
    this.embedder = opts.embedder;
    this.llm = opts.llm;
  }

  /** Run fn in a transaction pinned to this client's tenant. */
  async tx<T>(fn: (c: pg.PoolClient) => Promise<T>): Promise<T> {
    const c = await this.pool.connect();
    try {
      await c.query("BEGIN");
      await c.query("SELECT quipu.use_tenant($1)", [this.tenant]);
      const r = await fn(c);
      await c.query("COMMIT");
      return r;
    } catch (e) {
      await c.query("ROLLBACK").catch(() => {});
      throw e;
    } finally {
      c.release();
    }
  }

  /** Install/upgrade the schema (run once, as the database owner). */
  static async install(connectionString: string, appRole?: string): Promise<string> {
    const here = dirname(fileURLToPath(import.meta.url));
    const dir = [join(here, "..", "sql"), join(here, "..", "..", "..", "src", "quipu", "sql")].find((d) => existsSync(d))!;
    const c = new pg.Client({ connectionString });
    await c.connect();
    try {
      await c.query("BEGIN");
      await c.query("SET LOCAL client_min_messages = warning");
      await c.query("CREATE EXTENSION IF NOT EXISTS vector");
      for (const f of ["001_core.sql", "002_graph.sql", "003_retrieval.sql"]) await c.query(readFileSync(join(dir, f), "utf8"));
      if (appRole) await c.query("SELECT quipu.grant_app($1)", [appRole]);
      const { rows } = await c.query("SELECT value FROM quipu.meta WHERE key = 'version'");
      await c.query("COMMIT");
      return rows[0].value;
    } catch (e) {
      await c.query("ROLLBACK").catch(() => {});
      throw e;
    } finally {
      await c.end();
    }
  }

  async createTenant(name?: string): Promise<void> {
    const c = await this.pool.connect();
    try {
      await c.query("BEGIN");
      await c.query("SELECT quipu.create_tenant($1, $2)", [this.tenant, name ?? null]);
      await c.query("COMMIT");
    } finally {
      c.release();
    }
  }

  async createGraph(name: string, opts: { ontology?: Ontology; mode?: "open" | "strict"; textConfig?: string; embeddingDim?: number; existOk?: boolean } = {}): Promise<Graph> {
    const dim = opts.embeddingDim ?? this.embedder?.dim;
    if (!dim) throw new Error("embeddingDim is required when no embedder is configured");
    await this.tx(async (c) => {
      const exists = (await c.query("SELECT 1 FROM quipu.graphs WHERE name = $1", [name])).rowCount;
      if (exists && !opts.existOk) throw new Error(`graph ${name} already exists`);
      if (!exists)
        await c.query("SELECT quipu.create_graph($1, $2, $3, $4, $5)",
          [name, dim, opts.ontology ? JSON.stringify(opts.ontology) : null, opts.mode ?? opts.ontology?.mode ?? "open", opts.textConfig ?? "english"]);
      else if (opts.ontology)
        await c.query("SELECT quipu.set_ontology($1, $2, $3)", [name, JSON.stringify(opts.ontology), opts.mode ?? null]);
    });
    return new Graph(this, name);
  }

  graph(name: string): Graph {
    return new Graph(this, name);
  }

  async graphs(): Promise<{ name: string; embedding_dim: number; ontology_mode: string }[]> {
    return this.tx(async (c) => (await c.query("SELECT name, embedding_dim, ontology_mode FROM quipu.graphs ORDER BY name")).rows);
  }

  async end(): Promise<void> {
    await this.pool.end();
  }
}

export class Graph {
  constructor(readonly q: Quipu, readonly name: string) {}

  private one<T = any>(sql: string, params: unknown[]): Promise<T> {
    return this.q.tx(async (c) => Object.values((await c.query(sql, params)).rows[0] ?? {})[0] as T);
  }

  ontology(): Promise<Ontology> { return this.one("SELECT quipu.get_ontology($1)", [this.name]); }
  setOntology(o: Ontology, mode?: "open" | "strict"): Promise<Ontology> {
    return this.one("SELECT quipu.set_ontology($1, $2, $3)", [this.name, JSON.stringify(o), mode ?? null]);
  }
  stats(): Promise<Record<string, number>> { return this.one("SELECT quipu.stats($1)", [this.name]); }
  refreshStats(): Promise<unknown> { return this.one("SELECT quipu.refresh_stats($1)", [this.name]); }
  linkSynonyms(threshold = 0.85, k = 10): Promise<number> { return this.one("SELECT quipu.link_synonyms($1, $2, $3)", [this.name, threshold, k]); }
  delete(externalId: string): Promise<boolean> { return this.one("SELECT quipu.delete_document($1, $2)", [this.name, externalId]); }
  drop(): Promise<void> { return this.one("SELECT quipu.drop_graph($1)", [this.name]); }

  /** Low-level write: a fully built payload (embeddings, entities, relations). */
  ingest(payload: DocumentPayload): Promise<Record<string, number>> {
    return this.one("SELECT quipu.ingest($1, $2)", [this.name, JSON.stringify(payload)]);
  }

  /** Chunk, extract (LLM), embed and ingest documents. */
  async add(docs: DocumentIn[], opts: { extractGraph?: boolean; batchSize?: number; concurrency?: number; maxChars?: number } = {}): Promise<Record<string, number>[]> {
    const emb = this.q.embedder;
    if (!emb) throw new Error("an embedder is required to add documents");
    const extractGraph = opts.extractGraph ?? true;
    if (extractGraph && !this.q.llm) throw new Error("an LLM is required for extraction (or extractGraph: false)");
    const onto = extractGraph ? await this.ontology() : undefined;
    const flat: [number, string][] = [];
    docs.forEach((d, i) => (d.chunks ?? chunkText(d.text ?? "", opts.maxChars)).forEach((ch) => flat.push([i, ch])));
    const texts = flat.map(([, t]) => t);
    const exs: Extraction[] = texts.map(() => ({ entities: [], relations: [] }));
    if (extractGraph) {
      const bs = opts.batchSize ?? 4;
      const batches: number[][] = [];
      for (let i = 0; i < texts.length; i += bs) batches.push([...Array(Math.min(bs, texts.length - i)).keys()].map((j) => i + j));
      const conc = opts.concurrency ?? 4;
      for (let i = 0; i < batches.length; i += conc) {
        await Promise.all(batches.slice(i, i + conc).map(async (b) => {
          const res = await extract(this.q.llm!, b.map((j) => texts[j]), onto);
          b.forEach((j, n) => (exs[j] = conform(res[n], onto)));
        }));
      }
    }
    const chunkVecs = await emb.embed(texts, "passage");
    const names = [...new Set(exs.flatMap((e) => e.entities.map((x) => x.name)))];
    const facts = [...new Set(exs.flatMap((e) => e.relations.map((x) => x.fact!)))];
    const nv = new Map(names.length ? (await emb.embed(names, "entity")).map((v, i) => [names[i], v]) : []);
    const fv = new Map(facts.length ? (await emb.embed(facts, "fact")).map((v, i) => [facts[i], v]) : []);
    const payloads: DocumentPayload[] = docs.map((d) => ({ external_id: d.externalId, title: d.title, metadata: d.metadata ?? {}, chunks: [] }));
    flat.forEach(([di, text], i) => payloads[di].chunks.push({
      content: text, embedding: chunkVecs[i],
      entities: exs[i].entities.map((e) => ({ ...e, embedding: nv.get(e.name) })),
      relations: exs[i].relations.map((r) => ({ ...r, embedding: fv.get(r.fact!) })),
    }));
    const out = [];
    for (const p of payloads) out.push(await this.ingest(p));
    if (extractGraph) await this.linkSynonyms();
    await this.refreshStats();
    return out;
  }

  private async qvec(query: string): Promise<string | null> {
    return this.q.embedder ? vec((await this.q.embedder.embed([query], "query"))[0]) : null;
  }

  async retrieve(query: string, opts: RetrieveOptions = {}): Promise<Hit[]> {
    const qv = await this.qvec(query);
    const o: Record<string, unknown> = {
      mode: opts.mode ?? "graph", k: opts.k ?? 10, fact_k: opts.factK, link_k: opts.linkK,
      passage_weight: opts.passageWeight, seed_pool: opts.seedPool, damping: opts.damping, hops: opts.hops,
      max_nodes: opts.maxNodes, lexical: opts.lexical, fuse: opts.fuse,
      as_of: opts.asOf instanceof Date ? opts.asOf.toISOString() : opts.asOf,
      entities: opts.entities, fact_ids: opts.factIds,
    };
    if (opts.rerankFacts && this.q.llm && (o.mode === "graph")) {
      const facts = await this.facts(query, opts.factK ?? 20);
      const keep = await this.filterFacts(query, facts);
      if (keep.length) o.fact_ids = keep;
    }
    for (const key of Object.keys(o)) if (o[key] === undefined) delete o[key];
    return this.q.tx(async (c) => (await c.query(
      "SELECT * FROM quipu.retrieve($1, $2, $3::vector, $4)", [this.name, query, qv, JSON.stringify(o)])).rows.map((r) => ({
      chunkId: Number(r.chunk_id), documentId: Number(r.document_id), externalId: r.external_id, title: r.title,
      content: r.content, score: r.score, rank: r.rank, signals: r.signals,
    })));
  }

  async facts(query: string, k = 10, mode: "hybrid" | "dense" | "lexical" = "hybrid") {
    const qv = await this.qvec(query);
    return this.q.tx(async (c) => (await c.query("SELECT * FROM quipu.search_facts($1, $2, $3::vector, $4, $5)", [this.name, query, qv, k, mode])).rows);
  }

  async entities(query: string, k = 10, mode: "hybrid" | "dense" | "lexical" = "hybrid") {
    const qv = await this.qvec(query);
    return this.q.tx(async (c) => (await c.query("SELECT * FROM quipu.search_entities($1, $2, $3::vector, $4, $5)", [this.name, query, qv, k, mode])).rows);
  }

  neighbors(entity: string, limit = 50) {
    return this.q.tx(async (c) => (await c.query("SELECT * FROM quipu.neighbors($1, $2, $3)", [this.name, entity, limit])).rows);
  }

  context(chunkIds: number[], maxFacts = 50): Promise<{ facts: any[] }> {
    return this.one("SELECT quipu.context($1, $2::bigint[], $3)", [this.name, chunkIds, maxFacts]);
  }

  async ask(question: string, opts: RetrieveOptions = {}): Promise<{ text: string; hits: Hit[]; facts: any[] }> {
    if (!this.q.llm) throw new Error("an LLM is required to answer");
    const hits = await this.retrieve(question, { k: 5, ...opts });
    const { facts } = await this.context(hits.map((h) => h.chunkId));
    const passages = hits.map((h, i) => `[${i + 1}] ${h.title ? h.title + ": " : ""}${h.content}`).join("\n\n");
    const lines = facts.slice(0, 30).map((f) => `- ${f.fact ?? `${f.source} ${f.type} ${f.target}`}`).join("\n");
    const text = await this.q.llm.complete(
      `Answer the question using only the passages and facts below. Cite passages as [n]. If they do not contain the answer, say so.\n\nPassages:\n${passages}\n\nFacts:\n${lines}\n\nQuestion: ${question}`,
      { maxTokens: 1024 });
    return { text: text.trim(), hits, facts };
  }

  private async filterFacts(query: string, facts: any[]): Promise<number[]> {
    if (!facts.length) return [];
    const listing = facts.map((f, i) => `${i}. (${f.source}, ${f.type}, ${f.target})`).join("\n");
    try {
      const reply = await this.q.llm!.complete(`Question: ${query}\n\nCandidate facts:\n${listing}\n\nWhich facts could help answer the question, directly or as one step of a multi-step chain? Reply with JSON only: {"keep": [indices]}, at most 5.`, { maxTokens: 200 });
      const keep: unknown[] = JSON.parse(reply.slice(reply.indexOf("{"), reply.lastIndexOf("}") + 1)).keep ?? [];
      return keep.filter((i): i is number => Number.isInteger(i) && (i as number) >= 0 && (i as number) < facts.length).map((i) => Number(facts[i].relation_id));
    } catch {
      return [];
    }
  }
}

function conform(ex: Extraction, onto?: Ontology): Extraction {
  if (onto?.mode !== "strict") return ex;
  const etypes = new Set((onto.entities ?? []).map((e) => e.name));
  const rtypes = new Map((onto.relations ?? []).map((r) => [r.name, r]));
  const ents = new Map(ex.entities.filter((e) => etypes.has(e.type!)).map((e) => [e.name.toLowerCase(), e]));
  const rels = ex.relations.filter((r) => {
    const rt = rtypes.get(r.type!);
    const s = ents.get(r.source.toLowerCase()), t = ents.get(r.target.toLowerCase());
    if (!rt || !s || !t) return false;
    if (rt.source?.length && !rt.source.includes(s.type!)) return false;
    if (rt.target?.length && !rt.target.includes(t.type!)) return false;
    return true;
  });
  return { entities: [...ents.values()], relations: rels };
}

// ---------------------------------------------------------------------------
// Providers (fetch-based, no extra dependencies)
// ---------------------------------------------------------------------------
export class OpenAIEmbedder implements Embedder {
  constructor(readonly model = "text-embedding-3-small", readonly dim = 1536,
    private apiKey = process.env.OPENAI_API_KEY ?? "", private baseUrl = process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1") {}
  async embed(texts: string[]): Promise<number[][]> {
    const out: number[][] = [];
    for (let i = 0; i < texts.length; i += 128) {
      const r = await fetch(`${this.baseUrl}/embeddings`, {
        method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${this.apiKey}` },
        body: JSON.stringify({ model: this.model, input: texts.slice(i, i + 128), dimensions: this.dim }),
      });
      if (!r.ok) throw new Error(`embeddings failed: ${r.status} ${await r.text()}`);
      const j: any = await r.json();
      out.push(...j.data.sort((a: any, b: any) => a.index - b.index).map((d: any) => d.embedding));
    }
    return out;
  }
}

export class AnthropicLLM implements LLM {
  constructor(readonly model = "claude-haiku-5-5", private apiKey = process.env.ANTHROPIC_API_KEY ?? "") {}
  async complete(prompt: string, opts: { system?: string; maxTokens?: number } = {}): Promise<string> {
    const r = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": this.apiKey, "anthropic-version": "2023-06-01" },
      body: JSON.stringify({ model: this.model, max_tokens: opts.maxTokens ?? 4096, temperature: 0,
        system: opts.system, messages: [{ role: "user", content: prompt }] }),
    });
    if (!r.ok) throw new Error(`anthropic failed: ${r.status} ${await r.text()}`);
    const j: any = await r.json();
    return j.content.map((b: any) => b.text ?? "").join("");
  }
}

export class OpenAILLM implements LLM {
  constructor(readonly model = "gpt-4o-mini", private apiKey = process.env.OPENAI_API_KEY ?? "",
    private baseUrl = process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1") {}
  async complete(prompt: string, opts: { system?: string; maxTokens?: number } = {}): Promise<string> {
    const messages = [...(opts.system ? [{ role: "system", content: opts.system }] : []), { role: "user", content: prompt }];
    const r = await fetch(`${this.baseUrl}/chat/completions`, {
      method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${this.apiKey}` },
      body: JSON.stringify({ model: this.model, messages, temperature: 0, max_tokens: opts.maxTokens ?? 4096 }),
    });
    if (!r.ok) throw new Error(`chat failed: ${r.status} ${await r.text()}`);
    const j: any = await r.json();
    return j.choices[0].message.content;
  }
}
