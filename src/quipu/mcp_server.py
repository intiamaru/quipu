"""MCP server: gives any agent (Claude, Cursor, ...) a tenant-scoped graph memory in Postgres.

Config (Claude Code / Desktop):
  {"mcpServers": {"quipu": {"command": "quipu", "args": ["mcp"],
     "env": {"QUIPU_DATABASE_URL": "...", "QUIPU_TENANT": "me", "QUIPU_GRAPH": "memory"}}}}
"""
from __future__ import annotations

import json
import os
import time

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

from .config import from_env

mcp = FastMCP("quipu")
_q = None


def _graph(name: str | None):
    global _q
    if _q is None:
        _q = from_env()
    g = name or os.environ.get("QUIPU_GRAPH", "memory")
    if g not in {x["name"] for x in _q.graphs()}:
        _q.create_graph(g, exist_ok=True)
    return _q.graph(g)


@mcp.tool()
def remember(text: str, source: str = "", graph: str = "") -> str:
    """Store a piece of knowledge (notes, a decision, a document). It is split, turned into
    entities and facts, and linked into the graph. `source` names it (re-using a source replaces it)."""
    g = _graph(graph or None)
    ext = source or f"note-{int(time.time() * 1000)}"
    r = g.add(text, external_id=ext, title=source or None,
              extract_graph=g.q.extraction_llm is not None)
    return json.dumps({"stored": ext, **r})


@mcp.tool()
def recall(question: str, k: int = 5, graph: str = "") -> str:
    """Find the passages and facts most relevant to a question, following links between
    entities (multi-hop). Returns passages with their sources and the facts that connect them."""
    g = _graph(graph or None)
    hits = g.retrieve(question, k=k)
    facts = g.context([h.chunk_id for h in hits], max_facts=20)["facts"]
    return json.dumps({"passages": [{"source": h.external_id, "rank": h.rank, "text": h.content} for h in hits],
                       "facts": [f["fact"] or f"{f['source']} {f['type']} {f['target']}" for f in facts]},
                      indent=1)


@mcp.tool()
def about(entity: str, graph: str = "") -> str:
    """Everything the graph knows directly about one entity: its relations in and out."""
    return json.dumps(_graph(graph or None).neighbors(entity), default=str, indent=1)


@mcp.tool()
def forget(source: str, graph: str = "") -> str:
    """Delete a stored source and the facts only it supported."""
    return json.dumps({"deleted": _graph(graph or None).delete(source)})


def main():
    mcp.run()


if __name__ == "__main__":
    main()
