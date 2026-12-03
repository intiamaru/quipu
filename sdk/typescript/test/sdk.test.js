import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { Quipu, parseCompact, chunkText } from "../dist/index.js";

const DSN = process.env.QUIPU_TEST_DSN ?? "postgresql://app:app@localhost:5434/quipu";

const fakeEmbedder = {
  dim: 64,
  async embed(texts) {
    return texts.map((t) => {
      const v = new Array(64).fill(0);
      for (const w of t.toLowerCase().split(/[\s.,]+/).filter(Boolean)) v[parseInt(createHash("md5").update(w).digest("hex").slice(0, 8), 16) % 64] += 1;
      const n = Math.hypot(...v) || 1;
      return v.map((x) => x / n);
    });
  },
};

const TABLE = {
  Ada: ["E: Ada Lovelace | Person", "E: Charles Babbage | Person", "R: Ada Lovelace | collaborated_with | Charles Babbage"],
  "Babbage designed": ["E: Charles Babbage | Person", "E: Analytical Engine | Machine", "R: Charles Babbage | designed | Analytical Engine"],
  "Engine was": ["E: Analytical Engine | Machine", "E: 1837 | Date", "R: Analytical Engine | first_described_in | 1837"],
};
const fakeLLM = {
  async complete(prompt) {
    if (!prompt.includes("Passages:")) return "Answer: 1837";
    const out = [];
    for (const block of prompt.split("Passages:")[1].split("\n#")) {
      const b = block.trim().replace(/^#/, "");
      if (!b) continue;
      const [idx, ...rest] = b.split("\n");
      out.push(`#${idx.trim()}`);
      for (const [k, lines] of Object.entries(TABLE)) if (rest.join("\n").includes(k)) out.push(...lines);
    }
    return out.join("\n");
  },
};

test("parseCompact", () => {
  const ex = parseCompact("#0\nE: Marie Curie | person\nR: Marie Curie | born_in | Warsaw\n#1\nE: X | Thing", 2);
  assert.equal(ex[0].entities[0].type, "Person");
  assert.equal(ex[0].entities.length, 2); // Warsaw added as endpoint
  assert.equal(ex[0].relations[0].fact, "Marie Curie born in Warsaw");
  assert.equal(ex[1].entities[0].name, "X");
});

test("chunkText", () => {
  assert.deepEqual(chunkText("short"), ["short"]);
  assert.ok(chunkText(Array(10).fill("para ".repeat(50)).join("\n\n"), 600).every((c) => c.length <= 600));
});

test("end to end against Postgres", async () => {
  const tenant = "ts_" + Math.random().toString(36).slice(2, 10);
  const q = new Quipu({ connectionString: DSN, tenant, embedder: fakeEmbedder, llm: fakeLLM });
  try {
    await q.createTenant();
    const g = await q.createGraph("history");
    await g.add([
      { externalId: "ada", text: "Ada Lovelace worked closely with Charles Babbage on his machine." },
      { externalId: "babbage", text: "Charles Babbage designed the Analytical Engine." },
      { externalId: "engine", text: "The Analytical Engine was first described in 1837." },
      { externalId: "noise", text: "Tomatoes grow best in warm weather." },
    ], { batchSize: 2 });
    const st = await g.stats();
    assert.equal(st.entities, 4);
    assert.equal(st.relations, 3);
    const hits = await g.retrieve("When was the machine Ada Lovelace's collaborator designed first described?", { k: 3 });
    const ids = hits.map((h) => h.externalId);
    assert.ok(ids.includes("engine") && !ids.includes("noise"), ids.join(","));
    assert.ok((await g.neighbors("Charles Babbage")).length >= 2);
    const ans = await g.ask("When was the engine described?");
    assert.ok(ans.text.length > 0 && ans.hits.length > 0);
    assert.equal(await g.delete("noise"), true);
    // isolation: another tenant can't see the graph
    const other = new Quipu({ pool: q.pool, tenant: tenant + "_x" });
    await other.createTenant();
    assert.deepEqual(await other.graphs(), []);
  } finally {
    await q.end();
  }
});
