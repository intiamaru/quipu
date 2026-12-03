# ADR-005: Facts are bi-temporal and superseded, never deleted

**Date:** 2026-12-03 01:22 · **Status:** accepted

## Context
Agent memory and business knowledge change: "Ana is CEO of Acme" stops being true. Graphiti
(Zep) showed that tracking time on edges matters for agent memory. Overwriting loses history;
keeping both versions as live facts gives contradictory context.

## Decision
Relations carry two time axes:

- **valid time** `valid_from` / `valid_to`: when the fact held in the world.
- **transaction time** `created_at` / `expired_at`: when quipu believed it.

A relation sent with `"exclusive": true` (e.g. `lives_in`, `ceo_of`) expires the live relation of
the same type from the same source to a different target. Only live relations (`expired_at IS
NULL`) are unique per (source, type, target). `retrieve(..., as_of)` replays the graph as
known at any past time.

## Consequences
- "What did we know on March 1?" and "where did she live in 2019?" are both answerable.
- Expired rows stay in the table. Volume grows with churn; a retention job is a follow-up.
- Contradiction detection is explicit (`exclusive`), not LLM-judged on every write. That's cheaper and deterministic; LLM-judged invalidation is a possible add-on.
