"""End-to-end through the Python SDK with deterministic fake models."""
from conftest import APP, FakeEmbedder, FakeLLM

from quipu import Quipu, chunk_text

TABLE = {
    "Ada": ["E: Ada Lovelace | Person", "E: Charles Babbage | Person",
            "R: Ada Lovelace | collaborated_with | Charles Babbage"],
    "Babbage designed": ["E: Charles Babbage | Person", "E: Analytical Engine | Machine",
                         "R: Charles Babbage | designed | Analytical Engine"],
    "Engine was": ["E: Analytical Engine | Machine", "E: 1837 | Date",
                   "R: Analytical Engine | first_described_in | 1837"],
}

DOCS = [
    {"external_id": "ada", "text": "Ada Lovelace worked closely with Charles Babbage on his machine."},
    {"external_id": "babbage", "text": "Charles Babbage designed the Analytical Engine."},
    {"external_id": "engine", "text": "The Analytical Engine was first described in 1837."},
    {"external_id": "noise", "text": "Tomatoes grow best in warm weather."},
]


def test_end_to_end(tenant):
    llm = FakeLLM(TABLE)
    q = Quipu(APP, tenant=tenant, embedder=FakeEmbedder(), llm=llm)
    q.create_tenant()
    g = q.create_graph("history")
    res = g.add_many(DOCS, batch_size=2)
    assert len(res) == 4 and llm.calls == 2
    st = g.stats()
    assert st["entities"] == 4 and st["relations"] == 3
    hits = g.retrieve("When was the machine Ada Lovelace's collaborator designed first described?", k=3)
    ids = [h.external_id for h in hits]
    assert "engine" in ids and "noise" not in ids
    assert g.neighbors("Charles Babbage")
    facts = g.context([h.chunk_id for h in hits])["facts"]
    assert any(f["type"] == "designed" for f in facts)
    ans = g.ask("When was the engine described?")
    assert ans.text and ans.hits
    assert g.delete("noise")
    assert [x["name"] for x in q.graphs()] == ["history"]


def test_strict_mode_drops_off_schema_items(tenant):
    llm = FakeLLM(TABLE)
    q = Quipu(APP, tenant=tenant, embedder=FakeEmbedder(), llm=llm)
    q.create_tenant()
    g = q.create_graph("strict", mode="strict", ontology={
        "entities": [{"name": "Person"}], "relations": [{"name": "collaborated_with"}]})
    g.add_many(DOCS)
    st = g.stats()
    assert st["entities"] == 2 and st["relations"] == 1


def test_chunk_text():
    text = "\n\n".join(["para " * 50] * 10)
    chunks = chunk_text(text, max_chars=600)
    assert all(len(c) <= 600 for c in chunks) and len(chunks) >= 4
    assert chunk_text("short") == ["short"]


def test_versioned_documents(tenant):
    llm = FakeLLM({"Warsaw": ["E: Marie Curie | Person", "E: Warsaw | City", "R: Marie Curie | born_in | Warsaw"],
                   "Paris": ["E: Marie Curie | Person", "E: Paris | City", "R: Marie Curie | worked_in | Paris"]})
    q = Quipu(APP, tenant=tenant, embedder=FakeEmbedder(), llm=llm)
    q.create_tenant()
    g = q.create_graph("mem")
    t0 = q.conn.execute("SELECT clock_timestamp() AS t").fetchone()["t"]   # DB clock, not host
    r1 = g.put("note", "Curie was born in Warsaw.", title="Curie", metadata={"type": "bio"}, author="a")
    assert r1["version"] == 1
    r2 = g.put("note", "Curie worked in Paris.", title="Curie", metadata={"type": "bio"}, author="b")
    assert r2["version"] == 2 and r2["expired_facts"] == 1
    assert g.get("note")["content"] == "Curie worked in Paris."
    assert g.get("note", as_of=t0) is None
    assert [h["change"] for h in g.history("note")] == ["create", "update"]
    assert [d["external_id"] for d in g.documents(where={"type": "bio"})] == ["note"]
    ch = g.changes(t0)
    facts = {(c["change"], c["detail"]["type"]) for c in ch if c["kind"] == "fact"}
    assert ("added", "born_in") in facts and ("expired", "born_in") in facts and ("added", "worked_in") in facts
    calls = llm.calls
    r3 = g.put("note", "Curie worked in Paris.\n\nShe won a Nobel prize.", title="Curie", max_chars=30)
    assert r3["expired_facts"] == 0 and llm.calls == calls + 1   # only the new passage extracted
    assert g.remove("note") and g.get("note")["content"] is None
    assert g.documents() == []
