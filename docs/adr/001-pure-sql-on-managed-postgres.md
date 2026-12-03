# ADR-001: The engine is plain SQL + plpgsql + pgvector, nothing else

**Date:** 2026-12-03 01:22 · **Status:** accepted

## Context
The goal is a GraphRAG engine people can install on the Postgres they already run, including
managed services. Managed providers allow only an allow-list of extensions:

- pgvector is on every major one (RDS/Aurora, Cloud SQL, AlloyDB, Azure Flexible Server, Supabase, Neon, Crunchy Bridge, Timescale).
- Apache AGE (openCypher on Postgres) is available on Azure only. It is not on RDS, Cloud SQL, Supabase or Neon.
- PL/Python and custom C extensions are not allowed anywhere managed.
- Superuser is never available.

## Decision
quipu's whole database side is one schema, `quipu`, made of tables and plpgsql functions. It
needs only `CREATE EXTENSION vector` and runs as a normal (non-superuser) owner role. Graph
traversal uses recursive/set-based SQL, not a graph extension.

## Consequences
- `pip install quipu-graphrag && quipu install $DATABASE_URL` works on any provider; the same SQL file can be applied by any migration tool.
- Every operation is callable from any language as a SQL function, so SDKs are thin.
- Algorithms run in plpgsql, which is slower than C. PageRank is bounded to a neighborhood and uses damping 0.5, which keeps iterations at about 15 (see ADR-006).
- Temp tables are used inside retrieval, so `retrieve()` can't run on a read-only hot standby. A follow-up can replace them with array-based iteration.
