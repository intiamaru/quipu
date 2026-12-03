"""Database-level behavior, exercised as a non-superuser role (as on managed Postgres)."""
import json

import psycopg
import pytest
from psycopg.rows import dict_row

from conftest import ADMIN, APP

V = lambda *xs: "[" + ",".join(str(x) for x in xs) + "]"  # noqa: E731


def conn(dsn=APP):
    c = psycopg.connect(dsn, row_factory=dict_row, autocommit=True)
    c.execute("SET client_min_messages = warning")
    return c


def setup_graph(c, tenant, name="kb", ontology=None, mode="open"):
    c.execute("SELECT quipu.create_tenant(%s)", (tenant,))
    c.execute("SELECT quipu.use_tenant(%s, false)", (tenant,))
    c.execute("SELECT quipu.create_graph(%s, 3, %s, %s)", (name, json.dumps(ontology) if ontology else None, mode))


def ingest(c, doc, graph="kb"):
    return c.execute("SELECT quipu.ingest(%s, %s) AS r", (graph, json.dumps(doc))).fetchone()["r"]


CURIE = {"external_id": "curie", "title": "Curie", "chunks": [{
    "content": "Marie Curie was born in Warsaw. She lived in Paris.", "embedding": [1, 0, 0],
    "entities": [{"name": "Marie Curie", "type": "Person", "embedding": [1, .1, 0]},
                 {"name": "Warsaw", "type": "City", "embedding": [0, 1, 0]},
                 {"name": "Paris", "type": "City", "embedding": [0, 0, 1]}],
    "relations": [{"source": "Marie Curie", "type": "born_in", "target": "Warsaw",
                   "fact": "Marie Curie was born in Warsaw", "embedding": [.7, .7, 0]},
                  {"source": "Marie Curie", "type": "lives_in", "target": "Paris",
                   "fact": "Marie Curie lived in Paris", "embedding": [.7, 0, .7], "exclusive": True}]}]}


def test_ingest_and_stats(tenant):
    c = conn(); setup_graph(c, tenant)
    r = ingest(c, CURIE)
    assert r["chunks"] == 1 and r["entities"] == 3 and r["relations"] == 2
    s = c.execute("SELECT quipu.stats('kb') AS s").fetchone()["s"]
    assert s == {**s, "documents": 1, "chunks": 1, "entities": 3, "relations": 2}


def test_reingest_is_idempotent_and_accumulates_evidence(tenant):
    c = conn(); setup_graph(c, tenant)
    ingest(c, CURIE); ingest(c, CURIE)
    s = c.execute("SELECT quipu.stats('kb') AS s").fetchone()["s"]
    assert s["chunks"] == 1 and s["entities"] == 3 and s["relations"] == 2
    w = c.execute("SELECT weight FROM quipu.relations WHERE type = 'born_in'").fetchone()["weight"]
    assert w == 2.0


def test_tenant_isolation_app_mode(tenant):
    c = conn(); setup_graph(c, tenant); ingest(c, CURIE)
    other = tenant + "_x"
    c.execute("SELECT quipu.create_tenant(%s)", (other,))
    c.execute("SELECT quipu.use_tenant(%s, false)", (other,))
    for t in ("graphs", "chunks", "entities", "relations", "mentions", "documents"):
        assert c.execute(f"SELECT count(*) AS n FROM quipu.{t}").fetchone()["n"] == 0, t
    with pytest.raises(psycopg.errors.NoDataFound):
        c.execute("SELECT quipu.stats('kb')")
    # Writing into another tenant's rows is rejected by the policy's WITH CHECK.
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        c.execute("INSERT INTO quipu.graphs (tenant_id, name, embedding_dim) VALUES (%s, 'evil', 3)", (tenant,))


def test_no_tenant_no_rows(tenant):
    c = conn(); setup_graph(c, tenant); ingest(c, CURIE)
    c2 = conn()
    assert c2.execute("SELECT count(*) AS n FROM quipu.chunks").fetchone()["n"] == 0
    with pytest.raises(psycopg.errors.InvalidAuthorizationSpecification):
        c2.execute("SELECT quipu.create_graph('x', 3)")


def test_role_pinned_tenant_cannot_switch(tenant):
    c = conn(); setup_graph(c, tenant); ingest(c, CURIE)
    with conn(ADMIN) as a:
        a.execute("SELECT quipu.bind_role('pinned', %s)", (tenant,))
    p = conn("postgresql://pinned:pinned@localhost:5434/quipu")
    assert p.execute("SELECT count(*) AS n FROM quipu.chunks").fetchone()["n"] == 1
    p.execute("SELECT quipu.use_tenant('someone_else', false)")
    assert p.execute("SELECT quipu.current_tenant() AS t").fetchone()["t"] == tenant
    assert p.execute("SELECT count(*) AS n FROM quipu.chunks").fetchone()["n"] == 1
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        p.execute("SELECT * FROM quipu.tenant_roles")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        p.execute("SELECT quipu.create_tenant('someone_else')")
    with conn(ADMIN) as a:
        a.execute("DELETE FROM quipu.tenant_roles WHERE role_name = 'pinned'")


ONTO = {"entities": [{"name": "Person", "properties": {"born": {"type": "integer"},
                                                        "role": {"enum": ["ceo", "cto"]}}},
                     {"name": "City"}],
        "relations": [{"name": "born_in", "source": ["Person"], "target": ["City"]},
                      {"name": "knows", "source": ["Person"], "target": ["Person"], "symmetric": True}]}


def test_strict_ontology(tenant):
    c = conn(); setup_graph(c, tenant, ontology=ONTO, mode="strict")
    o = c.execute("SELECT quipu.get_ontology('kb') AS o").fetchone()["o"]
    assert o["mode"] == "strict" and {e["name"] for e in o["entities"]} == {"Person", "City"}
    bad = [
        {"entities": [{"name": "Acme", "type": "Company"}]},
        {"entities": [{"name": "Bob", "type": "Person", "properties": {"born": "x"}}]},
        {"entities": [{"name": "Bob", "type": "Person", "properties": {"born": 1.5}}]},
        {"entities": [{"name": "Bob", "type": "Person", "properties": {"role": "cfo"}}]},
        {"entities": [{"name": "Bob", "type": "Person"}, {"name": "Lima", "type": "City"}],
         "relations": [{"source": "Lima", "type": "born_in", "target": "Bob"}]},
        {"entities": [{"name": "Bob", "type": "Person"}, {"name": "Lima", "type": "City"}],
         "relations": [{"source": "Bob", "type": "flew_to", "target": "Lima"}]},
    ]
    for chunk in bad:
        with pytest.raises(psycopg.errors.CheckViolation):
            ingest(c, {"external_id": "bad", "chunks": [{"content": "x", **chunk}]})
    ok = ingest(c, {"external_id": "ok", "chunks": [{"content": "x", "entities": [
        {"name": "Bob", "type": "Person", "properties": {"born": 1980, "role": "ceo"}},
        {"name": "Lima", "type": "City"}], "relations": [{"source": "Bob", "type": "born_in", "target": "Lima"}]}]})
    assert ok["relations"] == 1


def test_symmetric_relations_dedupe(tenant):
    c = conn(); setup_graph(c, tenant, ontology=ONTO, mode="strict")
    for a, b in (("Ann", "Bob"), ("Bob", "Ann")):
        ingest(c, {"external_id": a + b, "chunks": [{"content": f"{a} knows {b}", "entities": [
            {"name": "Ann", "type": "Person"}, {"name": "Bob", "type": "Person"}],
            "relations": [{"source": a, "type": "knows", "target": b}]}]})
    rows = c.execute("SELECT weight FROM quipu.relations WHERE type = 'knows'").fetchall()
    assert len(rows) == 1 and rows[0]["weight"] == 2


def test_open_ontology_grows(tenant):
    c = conn(); setup_graph(c, tenant)
    ingest(c, CURIE)
    o = c.execute("SELECT quipu.get_ontology('kb') AS o").fetchone()["o"]
    assert {e["name"] for e in o["entities"]} >= {"Person", "City"}
    assert {r["name"] for r in o["relations"]} >= {"born_in", "lives_in"}


def test_temporal_supersession_and_as_of(tenant):
    c = conn(); setup_graph(c, tenant)
    ingest(c, CURIE)
    t_before = c.execute("SELECT now() AS t").fetchone()["t"]
    r = ingest(c, {"external_id": "later", "chunks": [{"content": "Curie moved to Sallanches.", "embedding": [0, 0, 1],
        "relations": [{"source": "Marie Curie", "source_type": "Person", "type": "lives_in", "target": "Sallanches",
                       "target_type": "City", "fact": "Curie lived in Sallanches", "exclusive": True,
                       "valid_from": "1934-01-01"}]}]})
    assert r["expired"] == 1
    live = c.execute("SELECT t.name FROM quipu.relations r JOIN quipu.entities t ON t.id = r.target_id "
                     "WHERE r.type = 'lives_in' AND r.expired_at IS NULL").fetchall()
    assert [x["name"] for x in live] == ["Sallanches"]
    old = c.execute("SELECT valid_to FROM quipu.relations WHERE type = 'lives_in' AND expired_at IS NOT NULL").fetchone()
    assert old["valid_to"].year == 1934
    nb = c.execute("SELECT name FROM quipu.neighbors('kb', 'Marie Curie') WHERE type = 'lives_in'").fetchall()
    assert [x["name"] for x in nb] == ["Sallanches"]


def test_retrieve_modes(tenant):
    c = conn(); setup_graph(c, tenant)
    ingest(c, CURIE)
    ingest(c, {"external_id": "warsaw", "chunks": [{"content": "Warsaw is the capital of Poland.", "embedding": [0, 1, .1],
        "entities": [{"name": "Warsaw", "type": "City", "embedding": [0, 1, 0]},
                     {"name": "Poland", "type": "Country", "embedding": [0, .9, .1]}],
        "relations": [{"source": "Warsaw", "type": "capital_of", "target": "Poland",
                       "fact": "Warsaw is the capital of Poland", "embedding": [0, .8, .2]}]}]})
    ingest(c, {"external_id": "noise", "chunks": [{"content": "Bananas are yellow fruit.", "embedding": [.1, .1, .9]}]})
    c.execute("SELECT quipu.refresh_stats('kb')")
    q = "In which country was Marie Curie born?"
    for mode in ("dense", "lexical", "hybrid", "graph"):
        rows = c.execute("SELECT external_id FROM quipu.retrieve('kb', %s, %s::vector, %s)",
                         (q, V(1, .2, 0), json.dumps({"mode": mode, "k": 3}))).fetchall()
        ids = [r["external_id"] for r in rows]
        assert ids and ids[0] == "curie", (mode, ids)
    # Multi-hop: the graph walks Curie -> Warsaw -> Poland and ranks the Warsaw passage above noise.
    rows = c.execute("SELECT external_id FROM quipu.retrieve('kb', %s, %s::vector, '{\"k\": 3}')",
                     (q, V(1, .2, 0))).fetchall()
    ids = [r["external_id"] for r in rows]
    assert ids.index("warsaw") < (ids.index("noise") if "noise" in ids else 99)
    fused = c.execute("SELECT external_id FROM quipu.retrieve('kb', %s, %s::vector, '{\"fuse\": true}')",
                      (q, V(1, .2, 0))).fetchall()
    assert fused[0]["external_id"] == "curie"


def test_bm25_prefers_rare_terms(tenant):
    c = conn(); setup_graph(c, tenant)
    for i in range(20):
        ingest(c, {"external_id": f"d{i}", "chunks": [{"content": f"common words appear here number {i}"}]})
    ingest(c, {"external_id": "rare", "chunks": [{"content": "common words and zanzibar"}]})
    c.execute("SELECT quipu.refresh_stats('kb')")
    rows = c.execute("SELECT external_id FROM quipu.retrieve('kb', 'common zanzibar', NULL, '{\"mode\": \"lexical\", \"k\": 3}')").fetchall()
    assert rows[0]["external_id"] == "rare"


def test_wrong_dimension_rejected(tenant):
    c = conn(); setup_graph(c, tenant); ingest(c, CURIE)
    with pytest.raises(psycopg.errors.InvalidParameterValue):
        c.execute("SELECT * FROM quipu.retrieve('kb', 'x', '[1,2]'::vector, '{\"mode\": \"dense\"}')")


def test_delete_document_cleans_up(tenant):
    c = conn(); setup_graph(c, tenant); ingest(c, CURIE)
    assert c.execute("SELECT quipu.delete_document('kb', 'curie') AS ok").fetchone()["ok"]
    s = c.execute("SELECT quipu.stats('kb') AS s").fetchone()["s"]
    assert s["chunks"] == 0 and s["entities"] == 0 and s["relations"] == 0


def test_synonyms(tenant):
    c = conn(); setup_graph(c, tenant)
    ingest(c, {"external_id": "a", "chunks": [{"content": "x", "entities": [
        {"name": "J. R. R. Tolkien", "type": "Person", "embedding": [1, 0, 0]},
        {"name": "Tolkien", "type": "Person", "embedding": [.99, .05, 0]},
        {"name": "Oxford", "type": "City", "embedding": [0, 1, 0]}]}]})
    n = c.execute("SELECT quipu.link_synonyms('kb', 0.9) AS n").fetchone()["n"]
    assert n == 1


def test_graph_drop_removes_indexes(tenant):
    c = conn(); setup_graph(c, tenant, name="tmp")
    gid = c.execute("SELECT quipu.graph_id('tmp') AS g").fetchone()["g"]
    q = "SELECT count(*) AS n FROM pg_indexes WHERE schemaname = 'quipu' AND indexname LIKE %s"
    assert c.execute(q, (f"%_emb_g{gid}",)).fetchone()["n"] == 3
    c.execute("SELECT quipu.drop_graph('tmp')")
    assert c.execute(q, (f"%_emb_g{gid}",)).fetchone()["n"] == 0
