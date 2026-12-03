"""quipu command line.

  quipu install $DATABASE_URL [--app-role app]      create/upgrade the schema (as the DB owner)
  quipu sql > quipu.sql                             print the install script (for migration tools)
  quipu tenant create                               create the tenant in QUIPU_TENANT
  quipu graph create NAME [--ontology o.json] [--strict]
  quipu graph list | ontology NAME | stats NAME
  quipu add NAME FILE... [--no-extract]             ingest text/markdown files
  quipu query NAME "question" [-k 5] [--mode graph] [--json]
  quipu ask NAME "question"
  quipu mcp                                         run the MCP server (stdio)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .install import install, sql_script


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quipu", description="GraphRAG inside Postgres")
    ap.add_argument("--tenant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("install"); p.add_argument("dsn"); p.add_argument("--app-role")
    sub.add_parser("sql")
    p = sub.add_parser("tenant"); p.add_argument("action", choices=["create"]); p.add_argument("--name")
    p = sub.add_parser("graph"); p.add_argument("action", choices=["create", "list", "ontology", "stats", "drop"])
    p.add_argument("name", nargs="?"); p.add_argument("--ontology"); p.add_argument("--strict", action="store_true")
    p.add_argument("--dim", type=int)
    p = sub.add_parser("add"); p.add_argument("graph"); p.add_argument("files", nargs="+")
    p.add_argument("--no-extract", action="store_true")
    p = sub.add_parser("query"); p.add_argument("graph"); p.add_argument("question"); p.add_argument("-k", type=int, default=5)
    p.add_argument("--mode", default="graph"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("ask"); p.add_argument("graph"); p.add_argument("question"); p.add_argument("-k", type=int, default=5)
    sub.add_parser("mcp")
    a = ap.parse_args(argv)

    if a.cmd == "install":
        print("quipu", install(a.dsn, a.app_role), "installed")
        return
    if a.cmd == "sql":
        sys.stdout.write(sql_script())
        return
    if a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
        return

    from .config import from_env
    light = a.cmd in ("tenant",) or (a.cmd == "graph" and a.action != "create")
    q = from_env(a.tenant, need_models=not light)
    if a.cmd == "tenant":
        q.create_tenant(a.name); print("tenant", q.tenant, "ready")
    elif a.cmd == "graph":
        if a.action == "list":
            for g in q.graphs():
                print(f"{g['name']}\t{g['embedding_dim']}d\t{g['ontology_mode']}")
        elif a.action == "create":
            onto = json.loads(Path(a.ontology).read_text()) if a.ontology else None
            q.create_graph(a.name, ontology=onto, mode="strict" if a.strict else "open", embedding_dim=a.dim)
            print("graph", a.name, "created")
        elif a.action == "ontology":
            print(json.dumps(q.graph(a.name).ontology(), indent=2))
        elif a.action == "stats":
            print(json.dumps(q.graph(a.name).stats(), indent=2))
        elif a.action == "drop":
            q.graph(a.name).drop(); print("dropped", a.name)
    elif a.cmd == "add":
        docs = [{"external_id": str(Path(f)), "title": Path(f).stem, "text": Path(f).read_text()} for f in a.files]
        for d, r in zip(docs, q.graph(a.graph).add_many(docs, extract_graph=not a.no_extract)):
            print(d["external_id"], json.dumps(r))
    elif a.cmd == "query":
        hits = q.graph(a.graph).retrieve(a.question, k=a.k, mode=a.mode)
        if a.json:
            print(json.dumps([h.__dict__ for h in hits], default=str, indent=1))
        else:
            for h in hits:
                print(f"#{h.rank} {h.score:.4f} [{h.external_id}] {h.content[:160].replace(chr(10), ' ')}")
    elif a.cmd == "ask":
        ans = q.graph(a.graph).ask(a.question, k=a.k)
        print(ans.text)
        print("\nsources:", ", ".join(h.external_id for h in ans.hits))


if __name__ == "__main__":
    main()
