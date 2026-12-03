"""Build clients from environment variables (used by the CLI and the MCP server).

QUIPU_DATABASE_URL   postgres connection string (app role)
QUIPU_TENANT         tenant id
QUIPU_GRAPH          default graph name
QUIPU_EMBEDDER       "openai:<model>[:dim]" | "local:<model>"          (default local:BAAI/bge-base-en-v1.5)
QUIPU_LLM            "anthropic:<model>" | "openai:<model>" | "claude-code:<model>"  (default anthropic:claude-haiku-5-5)
OPENAI_BASE_URL / OPENAI_API_KEY / ANTHROPIC_API_KEY as usual.
"""
from __future__ import annotations

import os

from .client import Quipu


def make_embedder(spec: str | None = None):
    spec = spec or os.environ.get("QUIPU_EMBEDDER", "local:BAAI/bge-base-en-v1.5")
    kind, _, rest = spec.partition(":")
    if kind == "openai":
        model, _, dim = rest.partition(":")
        from .embed import OpenAIEmbedder
        return OpenAIEmbedder(model or "text-embedding-3-small", dim=int(dim) if dim else None)
    if kind == "local":
        from .embed import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder(rest or "BAAI/bge-base-en-v1.5")
    raise ValueError(f"unknown embedder spec {spec!r}")


def make_llm(spec: str | None = None):
    spec = spec or os.environ.get("QUIPU_LLM", "anthropic:claude-haiku-5-5")
    kind, _, model = spec.partition(":")
    from . import llm
    if kind == "anthropic":
        return llm.AnthropicLLM(model or "claude-haiku-5-5")
    if kind == "openai":
        return llm.OpenAILLM(model or "gpt-4o-mini")
    if kind == "claude-code":
        return llm.ClaudeCodeLLM(model or "haiku")
    if kind == "none":
        return None
    raise ValueError(f"unknown llm spec {spec!r}")


def from_env(tenant: str | None = None, dsn: str | None = None, need_models: bool = True) -> Quipu:
    dsn = dsn or os.environ.get("QUIPU_DATABASE_URL") or os.environ.get("DATABASE_URL")
    tenant = tenant or os.environ.get("QUIPU_TENANT")
    if not dsn:
        raise SystemExit("set QUIPU_DATABASE_URL (or DATABASE_URL)")
    if not tenant:
        raise SystemExit("set QUIPU_TENANT or pass --tenant")
    return Quipu(dsn, tenant, embedder=make_embedder() if need_models else None,
                 llm=make_llm() if need_models else None)
