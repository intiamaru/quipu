# Architecture decision records

| #   | Decision | Date |
|-----|----------|------|
| [001](001-pure-sql-on-managed-postgres.md) | The engine is plain SQL + plpgsql + pgvector, nothing else | 2026-12-03 01:22 |
| [002](002-rls-tenancy-two-modes.md) | Tenancy by row level security, with an app mode and a role-pinned mode | 2026-12-03 01:22 |
| [003](003-per-graph-partial-hnsw.md) | One partial HNSW index per graph over a typed cast | 2026-12-03 01:22 |
| [004](004-ontology-as-data.md) | Each graph owns its ontology, enforced by triggers, strict or open | 2026-12-03 01:22 |
| [005](005-bitemporal-facts.md) | Facts are bi-temporal and superseded, never deleted | 2026-12-03 01:22 |
| [006](006-retrieval-ppr-in-sql.md) | Retrieval = BM25 + dense + fact seeds + personalized PageRank, all in SQL | 2026-12-03 01:30 |
| [007](007-json-ingest-contract.md) | One JSON document is the ingest contract for every language | 2026-12-03 01:30 |
| [008](008-compact-extraction.md) | Compact line format for LLM extraction | 2026-12-03 01:39 |
| [009](009-bounded-pagerank.md) | Bounded, hub-aware PageRank on arrays; precomputed BM25 stats | 2026-12-03 07:55 |
