"""Python client: tenant-scoped connections, graphs, ingestion and retrieval."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import psycopg
from psycopg.rows import dict_row

from .embed import CrossEncoderReranker, Embedder, to_pgvector  # noqa: F401
from .extract import Extraction, extract
from .install import install as _install
from .llm import LLM, parse_json


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    external_id: str
    title: str | None
    content: str
    score: float
    rank: int
    signals: dict = field(default_factory=dict)


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    facts: list[dict]


def chunk_text(text: str, max_chars: int = 1500, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking: packs paragraphs up to max_chars, splits long ones on sentences."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for p in paras:
        if len(p) <= max_chars:
            pieces.append(p)
            continue
        sents = re.split(r"(?<=[.!?])\s+", p)
        buf = ""
        for s in sents:
            if buf and len(buf) + len(s) + 1 > max_chars:
                pieces.append(buf)
                buf = buf[-overlap:] if overlap else ""
            buf = (buf + " " + s).strip()
        if buf:
            pieces.append(buf)
    chunks, buf = [], ""
    for p in pieces:
        if buf and len(buf) + len(p) + 2 > max_chars:
            chunks.append(buf)
            buf = ""
        buf = (buf + "\n\n" + p).strip()
    if buf:
        chunks.append(buf)
    return chunks


class Quipu:
    """Entry point. One instance per (database, tenant).

    >>> q = Quipu("postgresql://app@db/kb", tenant="acme", embedder=..., llm=...)
    >>> g = q.create_graph("support", ontology={...})
    >>> g.add("Ada Lovelace worked with Charles Babbage ...", external_id="ada")
    >>> g.retrieve("Who did Ada work with?")
    """

    def __init__(self, dsn: str, tenant: str, embedder: Embedder | None = None,
                 llm: LLM | None = None, extraction_llm: LLM | None = None):
        self.dsn = dsn
        self.tenant = tenant
        self.embedder = embedder
        self.llm = llm
        self.extraction_llm = extraction_llm or llm
        self._conn: psycopg.Connection | None = None

    # -- connections ---------------------------------------------------------
    @property
    def conn(self) -> psycopg.Connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self.dsn, row_factory=dict_row, autocommit=True)
            self._conn.execute("SET client_min_messages = warning")
        return self._conn

    @contextmanager
    def tx(self, conn: psycopg.Connection | None = None):
        """A transaction pinned to this client's tenant."""
        c = conn or self.conn
        with c.transaction():
            c.execute("SELECT quipu.use_tenant(%s)", (self.tenant,))
            yield c

    def close(self):
        if self._conn is not None:
            self._conn.close()

    # -- admin -------------------------------------------------------------
    def install(self, app_role: str | None = None) -> str:
        return _install(self.conn, app_role)

    def create_tenant(self, name: str | None = None) -> None:
        with self.conn.transaction():
            self.conn.execute("SELECT quipu.create_tenant(%s, %s)", (self.tenant, name))

    def create_graph(self, name: str, ontology: dict | None = None, mode: str = "open",
                     text_config: str = "english", embedding_dim: int | None = None,
                     exist_ok: bool = False) -> "Graph":
        dim = embedding_dim or (self.embedder.dim if self.embedder else None)
        if not dim:
            raise ValueError("embedding_dim is required when no embedder is configured")
        with self.tx() as c:
            exists = c.execute("SELECT 1 FROM quipu.graphs WHERE name = %s", (name,)).fetchone()
            if exists and not exist_ok:
                raise ValueError(f"graph {name!r} already exists")
            if not exists:
                c.execute("SELECT quipu.create_graph(%s, %s, %s, %s, %s)",
                          (name, dim, json.dumps(ontology) if ontology else None, mode, text_config))
            elif ontology:
                c.execute("SELECT quipu.set_ontology(%s, %s, %s)", (name, json.dumps(ontology), mode))
        return Graph(self, name)

    def graph(self, name: str) -> "Graph":
        return Graph(self, name)

    def graphs(self) -> list[dict]:
        with self.tx() as c:
            return c.execute("SELECT name, embedding_dim, ontology_mode, created_at FROM quipu.graphs "
                             "ORDER BY name").fetchall()


class Graph:
    def __init__(self, client: Quipu, name: str):
        self.q = client
        self.name = name

    # -- schema ------------------------------------------------------------
    def ontology(self) -> dict:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.get_ontology(%s) AS o", (self.name,)).fetchone()["o"]

    def set_ontology(self, ontology: dict, mode: str | None = None) -> dict:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.set_ontology(%s, %s, %s) AS o",
                             (self.name, json.dumps(ontology), mode)).fetchone()["o"]

    def drop(self) -> None:
        with self.q.tx() as c:
            c.execute("SELECT quipu.drop_graph(%s)", (self.name,))

    # -- ingestion -----------------------------------------------------------
    def ingest_payload(self, payload: dict) -> dict:
        """Low-level: write a pre-built payload (see quipu.ingest in SQL)."""
        with self.q.tx() as c:
            return c.execute("SELECT quipu.ingest(%s, %s) AS r",
                             (self.name, json.dumps(payload))).fetchone()["r"]

    def _conform(self, ex: Extraction, onto: dict) -> Extraction:
        """Make an extraction safe to write: strict graphs drop off-ontology items; open graphs
        declare relation endpoints the model forgot to list."""
        ents = {e["name"].lower(): e for e in ex.entities}
        if onto.get("mode") == "strict":
            etypes = {e["name"] for e in onto.get("entities", [])}
            rtypes = {r["name"]: r for r in onto.get("relations", [])}
            ents = {k: e for k, e in ents.items() if e["type"] in etypes}
            rels = []
            for r in ex.relations:
                rt = rtypes.get(r["type"])
                s, t = ents.get(r["source"].lower()), ents.get(r["target"].lower())
                if not rt or not s or not t:
                    continue
                if rt.get("source") and s["type"] not in rt["source"]:
                    continue
                if rt.get("target") and t["type"] not in rt["target"]:
                    continue
                rels.append(r)
            return Extraction(list(ents.values()), rels)
        for r in ex.relations:
            for side in ("source", "target"):
                if r[side].lower() not in ents:
                    ents[r[side].lower()] = {"name": r[side], "type": r.get(f"{side}_type", "Entity"),
                                             "description": ""}
                    r[f"{side}_type"] = ents[r[side].lower()]["type"]
        return Extraction(list(ents.values()), ex.relations)

    def build_payloads(self, docs: Sequence[dict], extract_graph: bool = True,
                       batch_size: int = 4, workers: int = 4, max_chars: int = 1500,
                       known: dict[str, Extraction] | None = None) -> list[dict]:
        """docs: [{"text" | "chunks", "external_id", "title", "metadata"}] -> ingest payloads.
        Runs chunking, LLM extraction (batched, parallel) and embedding."""
        emb = self.q.embedder
        if emb is None:
            raise ValueError("an embedder is required to add documents")
        onto = self.ontology() if extract_graph else {}
        flat: list[tuple[int, str]] = []
        for di, d in enumerate(docs):
            chunks = d.get("chunks") or chunk_text(d["text"], max_chars=max_chars)
            flat.extend((di, ch) for ch in chunks)
        texts = [t for _, t in flat]
        known = known or {}
        extractions: list[Extraction] = [known.get(t, Extraction()) for t in texts]
        todo = [i for i, t in enumerate(texts) if t not in known]
        if extract_graph and todo:
            llm = self.q.extraction_llm
            if llm is None:
                raise ValueError("an LLM is required for graph extraction (or pass extract_graph=False)")
            batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idxs, res in zip(batches, pool.map(
                        lambda b: extract(llm, [texts[i] for i in b], onto), batches)):
                    for i, ex in zip(idxs, res):
                        extractions[i] = self._conform(ex, onto)
        chunk_vecs = emb.embed(texts, "passage")
        names = sorted({e["name"] for ex in extractions for e in ex.entities})
        facts = sorted({r["fact"] for ex in extractions for r in ex.relations})
        name_vec = dict(zip(names, emb.embed(names, "entity"))) if names else {}
        fact_vec = dict(zip(facts, emb.embed(facts, "fact"))) if facts else {}

        payloads = [{"external_id": d.get("external_id") or d.get("id"), "title": d.get("title"),
                     "metadata": d.get("metadata") or {}, "chunks": []} for d in docs]
        for (di, text), vec, ex in zip(flat, chunk_vecs, extractions):
            payloads[di]["chunks"].append({
                "content": text, "embedding": vec,
                "entities": [{**e, "embedding": name_vec.get(e["name"])} for e in ex.entities],
                "relations": [{**r, "embedding": fact_vec.get(r["fact"])} for r in ex.relations],
            })
        return payloads

    def add(self, text: str, external_id: str | None = None, title: str | None = None,
            metadata: dict | None = None, **kw) -> dict:
        return self.add_many([{"text": text, "external_id": external_id, "title": title,
                               "metadata": metadata}], **kw)[0]

    def add_many(self, docs: Sequence[dict], link_synonyms: bool = True, bulk: bool = False,
                 **kw) -> list[dict]:
        """bulk=True drops the graph's vector indexes during the load and rebuilds them once at
        the end: much faster for large initial loads, but dense search is slow meanwhile."""
        payloads = self.build_payloads(docs, **kw)
        if bulk:
            with self.q.tx() as c:
                c.execute("SELECT quipu.begin_bulk_load(%s)", (self.name,))
        try:
            results = [self.ingest_payload(p) for p in payloads]
        finally:
            if bulk:
                with self.q.tx() as c:
                    c.execute("SET LOCAL maintenance_work_mem = '1GB'")
                    c.execute("SELECT quipu.end_bulk_load(%s)", (self.name,))
        if link_synonyms:
            self.link_synonyms()
        self.refresh_stats()
        return results

    def delete(self, external_id: str) -> bool:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.delete_document(%s, %s) AS ok",
                             (self.name, external_id)).fetchone()["ok"]

    # -- versioned documents (system of record) ----------------------------------
    def put(self, external_id: str, text: str, title: str | None = None,
            metadata: dict | None = None, author: str | None = None,
            chunks: Sequence[str] | None = None, **kw) -> dict:
        """Create or replace a document as a new version; the full text is kept in its revision.
        Facts the new text no longer supports are expired, not deleted."""
        payload = self.build_payloads([{"text": text, "chunks": chunks, "external_id": external_id,
                                        "title": title, "metadata": metadata}],
                                      known=self._known(external_id), **kw)[0]
        payload["text"] = text
        with self.q.tx() as c:
            r = c.execute("SELECT quipu.put_document(%s, %s, %s) AS r",
                          (self.name, json.dumps(payload), author)).fetchone()["r"]
        self.link_synonyms()
        self.refresh_stats()
        return r

    def _known(self, external_id: str) -> dict[str, Extraction]:
        """What the graph already extracted from each current chunk of a document, keyed by the
        chunk text: unchanged passages keep their facts instead of being re-extracted (LLM
        output varies run to run, which would churn facts on every edit)."""
        out: dict[str, Extraction] = {}
        with self.q.tx() as c:
            chunks = c.execute(
                "SELECT c.id, c.content FROM quipu.chunks c JOIN quipu.documents d ON d.id = c.document_id "
                "WHERE d.graph_id = quipu.graph_id(%s) AND d.external_id = %s", (self.name, external_id)).fetchall()
            for ch in chunks:
                ents = c.execute(
                    "SELECT e.name, e.type, coalesce(e.description, '') AS description FROM quipu.mentions m "
                    "JOIN quipu.entities e ON e.id = m.entity_id WHERE m.chunk_id = %s", (ch["id"],)).fetchall()
                rels = c.execute(
                    "SELECT s.name AS source, s.type AS source_type, r.type, o.name AS target, "
                    "o.type AS target_type, r.fact FROM quipu.relation_sources rs "
                    "JOIN quipu.relations r ON r.id = rs.relation_id AND r.expired_at IS NULL "
                    "JOIN quipu.entities s ON s.id = r.source_id JOIN quipu.entities o ON o.id = r.target_id "
                    "WHERE rs.chunk_id = %s", (ch["id"],)).fetchall()
                out[ch["content"]] = Extraction([dict(e) for e in ents], [dict(r) for r in rels])
        return out

    def remove(self, external_id: str, author: str | None = None) -> bool:
        """Delete a document but keep its history (revision 'delete', facts expired)."""
        with self.q.tx() as c:
            return c.execute("SELECT quipu.remove_document(%s, %s, %s) AS ok",
                             (self.name, external_id, author)).fetchone()["ok"]

    def get(self, external_id: str, as_of=None) -> dict | None:
        """The document's text and metadata, now or as of a timestamp."""
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.get_document(%s, %s, %s)",
                             (self.name, external_id, as_of)).fetchone()

    def history(self, external_id: str) -> list[dict]:
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.document_history(%s, %s)",
                             (self.name, external_id)).fetchall()

    def documents(self, where: dict | None = None, since=None, until=None) -> list[dict]:
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.list_documents(%s, %s, %s, %s)",
                             (self.name, json.dumps(where) if where else None, since, until)).fetchall()

    def changes(self, since, until=None) -> list[dict]:
        """Document revisions and facts added/expired in [since, until)."""
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.changes(%s, %s, %s)",
                             (self.name, since, until)).fetchall()

    def link_synonyms(self, threshold: float = 0.85, k: int = 10, only_new: bool = True) -> int:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.link_synonyms(%s, %s, %s, %s) AS n",
                             (self.name, threshold, k, only_new)).fetchone()["n"]

    def refresh_stats(self) -> dict:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.refresh_stats(%s) AS s", (self.name,)).fetchone()["s"]

    def stats(self) -> dict:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.stats(%s) AS s", (self.name,)).fetchone()["s"]

    # -- retrieval -----------------------------------------------------------
    def _qvec(self, query: str):
        return to_pgvector(self.q.embedder.embed([query], "query")[0]) if self.q.embedder else None

    def retrieve(self, query: str, k: int = 10, mode: str = "graph", rerank_facts: bool = False,
                 query_entities: bool = False, embedding: Sequence[float] | None = None,
                 reranker=None, rerank_depth: int = 30, **options: Any) -> list[Hit]:
        """mode: graph (default) | hybrid | dense | lexical.

        rerank_facts: ask the LLM which retrieved facts matter before seeding PageRank
                      (HippoRAG 2's "recognition memory"; one extra LLM call).
        query_entities: ask the LLM for the entities named in the query (one extra call).
        Other options go straight to quipu.retrieve() (fact_k, link_k, damping, fuse, as_of...).
        """
        qv = to_pgvector(embedding) if embedding is not None else self._qvec(query)
        opts = {"mode": mode, "k": max(k, rerank_depth) if reranker else k, **options}
        if mode == "graph" and rerank_facts and self.q.llm is not None:
            facts = self.facts(query, k=options.get("fact_k", 20), embedding=qv)
            keep = self._filter_facts(query, facts)
            if keep:
                opts["fact_ids"] = keep
        if mode == "graph" and query_entities and self.q.llm is not None:
            opts["entities"] = self._query_entities(query)
        with self.q.tx() as c:
            rows = c.execute("SELECT * FROM quipu.retrieve(%s, %s, %s::vector, %s)",
                             (self.name, query, qv, json.dumps(opts))).fetchall()
        hits = [Hit(**r) for r in rows]
        if reranker is not None and hits:
            scores = reranker.scores(query, [h.content for h in hits])
            hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])][:k]
            for i, (h, s) in enumerate(zip(hits, sorted(scores, reverse=True))):
                h.rank, h.signals = i + 1, {**h.signals, "rerank": s, "first_stage_score": h.score}
                h.score = s
        return hits

    def facts(self, query: str, k: int = 10, mode: str = "hybrid", embedding=None) -> list[dict]:
        qv = embedding if isinstance(embedding, str) else (
            to_pgvector(embedding) if embedding is not None else self._qvec(query))
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.search_facts(%s, %s, %s::vector, %s, %s)",
                             (self.name, query, qv, k, mode)).fetchall()

    def entities(self, query: str, k: int = 10, mode: str = "hybrid") -> list[dict]:
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.search_entities(%s, %s, %s::vector, %s, %s)",
                             (self.name, query, self._qvec(query), k, mode)).fetchall()

    def neighbors(self, entity: str, limit: int = 50) -> list[dict]:
        with self.q.tx() as c:
            return c.execute("SELECT * FROM quipu.neighbors(%s, %s, %s)",
                             (self.name, entity, limit)).fetchall()

    def context(self, chunk_ids: Iterable[int], max_facts: int = 50) -> dict:
        with self.q.tx() as c:
            return c.execute("SELECT quipu.context(%s, %s, %s) AS c",
                             (self.name, list(chunk_ids), max_facts)).fetchone()["c"]

    def ask(self, question: str, k: int = 5, **kw) -> Answer:
        """Retrieve, then answer with the configured LLM, citing passages."""
        if self.q.llm is None:
            raise ValueError("an LLM is required to answer")
        hits = self.retrieve(question, k=k, **kw)
        facts = self.context([h.chunk_id for h in hits]).get("facts", [])
        passages = "\n\n".join(f"[{i + 1}] {(h.title + ': ') if h.title else ''}{h.content}"
                               for i, h in enumerate(hits))
        fact_lines = "\n".join(f"- {f['fact'] or (f['source'] + ' ' + f['type'] + ' ' + f['target'])}"
                               for f in facts[:30])
        prompt = (f"Answer the question using only the passages and facts below. Cite passages "
                  f"as [n]. If they do not contain the answer, say so.\n\nPassages:\n{passages}\n\n"
                  f"Facts:\n{fact_lines}\n\nQuestion: {question}")
        return Answer(self.q.llm.complete(prompt, max_tokens=1024).strip(), hits, facts)

    # -- LLM helpers ---------------------------------------------------------
    def _filter_facts(self, query: str, facts: list[dict]) -> list[int]:
        if not facts:
            return []
        listing = "\n".join(f"{i}. ({f['source']}, {f['type']}, {f['target']}) {f['fact'] or ''}"
                            for i, f in enumerate(facts))
        prompt = (f"Question: {query}\n\nCandidate facts:\n{listing}\n\nWhich facts could help "
                  f"answer the question, directly or as one step of a multi-step chain? Reply with "
                  f'JSON only: {{"keep": [indices]}}, at most 5, most useful first.')
        try:
            keep = parse_json(self.q.llm.complete(prompt, max_tokens=200)).get("keep", [])
            return [facts[i]["relation_id"] for i in keep if isinstance(i, int) and 0 <= i < len(facts)]
        except Exception:
            return []

    def _query_entities(self, query: str) -> list[str]:
        prompt = (f'List the named entities in this question. Reply with JSON only: {{"entities": [..]}}\n\n'
                  f"Question: {query}")
        try:
            ents = parse_json(self.q.llm.complete(prompt, max_tokens=200)).get("entities", [])
            return [str(e) for e in ents if e]
        except Exception:
            return []
