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
