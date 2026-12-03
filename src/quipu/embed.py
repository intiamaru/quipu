"""Embedding backends. Anything with `.dim` and `.embed(texts, kind)` works."""

from __future__ import annotations

import os
from typing import Literal, Protocol, Sequence

import httpx

Kind = Literal["passage", "query", "entity", "fact"]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str], kind: Kind = "passage") -> list[list[float]]: ...


# Instruction prefixes for models trained with them.
_QUERY_PREFIX = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "e5": "query: ",
    "nomic": "search_query: ",
}
_PASSAGE_PREFIX = {"e5": "passage: ", "nomic": "search_document: "}


def _family(model: str) -> str | None:
    m = model.lower()
    for fam in ("bge", "e5", "nomic"):
        if fam in m:
            return fam
    return None


class SentenceTransformerEmbedder:
    """Local embeddings (CPU, CUDA or Apple MPS). `pip install quipu-graphrag[local]`."""

    def __init__(self, model: str = "BAAI/bge-base-en-v1.5", device: str | None = None,
                 batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.batch_size = batch_size
        self.family = _family(model)

    def embed(self, texts, kind: Kind = "passage"):
        if not texts:
            return []
        if kind == "query":
            prefix = _QUERY_PREFIX.get(self.family, "")
        else:
            prefix = _PASSAGE_PREFIX.get(self.family, "")
        vecs = self.model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]


class OpenAIEmbedder:
    """OpenAI-compatible /embeddings endpoint (OpenAI, Azure, Ollama, vLLM, TEI, LiteLLM...)."""

    def __init__(self, model: str = "text-embedding-3-small", dim: int | None = None,
                 base_url: str | None = None, api_key: str | None = None, batch_size: int = 128):
        self.model_name = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.batch_size = batch_size
        self._dim_param = dim
        self.dim = dim or {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072,
                           "text-embedding-ada-002": 1536}.get(model, 0)
        self.http = httpx.Client(timeout=120)
        if not self.dim:
            self.dim = len(self.embed(["dimension probe"])[0])

    def embed(self, texts, kind: Kind = "passage"):
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            body = {"model": self.model_name, "input": list(texts[i:i + self.batch_size])}
            if self._dim_param:
                body["dimensions"] = self._dim_param
            r = self.http.post(f"{self.base_url}/embeddings", json=body,
                               headers={"Authorization": f"Bearer {self.api_key}"})
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return out


def to_pgvector(v: Sequence[float] | None) -> str | None:
    """Text form pgvector accepts; avoids needing the pgvector Python adapter."""
    if v is None:
        return None
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


class CrossEncoderReranker:
    """Optional second stage: rescore the top passages with a cross-encoder (local)."""

    def __init__(self, model: str = "BAAI/bge-reranker-base", device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model
        self.model = CrossEncoder(model, device=device)

    def scores(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], show_progress_bar=False)]
