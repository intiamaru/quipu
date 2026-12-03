# ADR-003: One partial HNSW index per graph over a typed cast

**Date:** 2026-12-03 01:22 · **Status:** accepted

## Context
Tenants pick their own embedding models (384, 768, 1024, 1536... dims). A pgvector HNSW index needs
a fixed dimension. A single shared index also has the known *filtered ANN* problem: the index
returns the global top-k, then the tenant filter discards most of it, and recall drops.

## Decision
Embedding columns are untyped `vector`. When a graph is created, quipu creates, for each of
chunks/entities/relations:

```sql
CREATE INDEX chunks_emb_g42 ON quipu.chunks
  USING hnsw ((embedding::vector(768)) vector_cosine_ops) WHERE graph_id = 42;
```

Dense search is built with dynamic SQL so the planner sees the literal `graph_id = 42` and
the same cast, and walks that graph's own index.

## Consequences
- Each graph has its own dimension and model; mixing models across graphs is fine.
- No filtered-ANN recall loss: the index holds only that graph's vectors.
- Dropping a graph drops its indexes.
- Many tiny graphs mean many small indexes. That's fine up to thousands of graphs per database; beyond that, a shared-index mode with pgvector 0.8 iterative scans is the planned option.
- HNSW is limited to 2000 dims for `vector`. Larger graphs fall back to exact scan (`halfvec` is a follow-up).
