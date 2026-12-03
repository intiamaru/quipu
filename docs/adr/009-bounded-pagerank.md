# ADR-009: Bounded, hub-aware PageRank on arrays

**Date:** 2026-12-03 07:55 · **Status:** accepted

## Context
First measurement on the MuSiQue graph (11.6k passages, 108k entities, 170k facts):
graph retrieval took **7–17 s** per query. Profile of one query:

| Phase | 3 hops | 2 hops |
|---|---:|---:|
| BFS neighborhood | 0.9 s (50,000 nodes, capped) | 1.3 s (17k nodes) |
| Edge list | 0.6 s | 0.4 s |
| Power iteration (UPDATE per step) | 4.6 s | 1.4 s |
| BM25 over 170k facts | 2.6 s | 2.6 s |

Causes: (1) 200 passage seeds each expanded 3 hops, which reaches most of the graph;
(2) hub entities (a country, a year: up to 2,871 links, median 3) pull in thousands of
neighbors; (3) every PageRank step rewrote all node rows (MVCC churn); (4) BM25 counted document
frequencies per query, and common words nominated most of the corpus as candidates.

## Decision
1. **Passage seeds expand `passage_hops` (1) steps** into their own entities; multi-hop expansion runs from entity seeds (`hops`, 3).
2. **Hubs aren't expanded:** entities with degree > `hub_degree` (200) are in the graph and receive mass, but their neighbors aren't added. Degrees are precomputed in `quipu.entity_degree` by `refresh_stats()` (a separate table, so entity rows and their HNSW index aren't rewritten).
3. **Power iteration on arrays:** nodes get dense indices; edges become three arrays; each step is one aggregate over `unnest()`. At most 20 steps, stopping at L1 change < 1e-5 (damping 0.5 halves the error per step).
4. **BM25 statistics precomputed** in `quipu.term_stats` (`ts_stat`, at refresh). Only selective terms (df ≤ 5% of N) nominate candidates; all terms score them.

## Consequences
- PageRank: 5k nodes / 27k edges / 89 ms of iteration (vs 50k / 287k / 5.7 s), measured with two ingest jobs running on the same machine. Clean latency numbers are in `bench/RESULTS.md`.
- The neighborhood is an approximation of HippoRAG 2's whole-graph PageRank. With damping 0.5, mass three hops away is ≤ 12.5% of the seed mass, so distant nodes matter little; the benchmark measures the effect.
- `refresh_stats()` must run after bulk loads (the SDK does it after `add_many`). Without it, BM25 falls back to counting and hubs are expanded.
- **Operational lesson:** reinstalling the schema (`ALTER TABLE`, policies) during an ingest deadlocked it. Upgrades that touch tables must run while writers are paused; function-only upgrades are safe online.

## Addendum 08:22: bulk loads and lock scope
`begin_bulk_load` / `end_bulk_load` drop and rebuild a graph's HNSW indexes: 2Wiki ingested at
26 docs/s instead of ~10. But `CREATE INDEX` (non-concurrent, since it runs inside a function)
takes a table-level SHARE lock on `quipu.chunks` / `entities` / `relations`, which blocks writes
to **every** graph while it builds. Observed: the MuSiQue resume waited on the 2Wiki index build.

- Today: bulk mode is for initial loads and maintenance windows; normal ingest keeps indexes live.
- Follow-up (ADR candidate): LIST-partition the content tables by `graph_id`, so each graph's indexes and locks live on its own partition, and graph drops become `DROP TABLE`.
- `shared_buffers` matters: with the 128 MB default, HNSW inserts were IO-bound (16 s for one document). At 2 GB the same load ran ~3× faster. Size it to hold the graph's HNSW indexes.
