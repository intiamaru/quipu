# ADR-006: Retrieval = BM25 + dense + fact seeds + personalized PageRank, all in SQL

**Date:** 2026-12-03 01:30 · **Status:** accepted (defaults tuned by the benchmark, see `bench/RESULTS.md`)

## Context
The GraphRAG designs that matter, and what the literature says about them:

| Design | Core idea | Strong at | Weak at |
|---|---|---|---|
| Vector RAG | dense top-k passages | single-hop, paraphrase | multi-hop: the 2nd hop isn't similar to the question |
| Microsoft GraphRAG | LLM community summaries, global map-reduce | "what are the themes" questions | cost; factual multi-hop QA |
| LightRAG | dual-level keywords: entity (local) + relation (global) | cheap, incremental | multi-hop recall (HippoRAG 2 reports it below vector RAG) |
| HippoRAG 2 | facts link query to entities; personalized PageRank over entity + passage graph | multi-hop QA, best published recall on MuSiQue/2Wiki/HotpotQA | needs a whole-graph PPR in memory (igraph) |
| Graphiti (Zep) | temporal episodes, edge invalidation, hybrid search | agent memory over time | not a document QA retriever |

## Decision
`quipu.retrieve()` implements a HippoRAG 2-style pipeline in plpgsql, plus the parts the others
do better:

1. **Fact seeds:** hybrid (dense + BM25) search over relation facts. Endpoints become entity seeds, weighted by the fact score divided by the entity's passage count (specificity), top `link_k` kept. Optional LLM fact filter (HippoRAG 2's recognition memory) and query NER from the client.
2. **Passage seeds:** hybrid scores of the top `seed_pool` passages × `passage_weight` (0.05).
3. **Personalized PageRank** over the neighborhood of the seeds: entity–entity (facts, weighted by evidence count), entity–entity synonym edges (embedding similarity ≥ 0.85), entity–passage (mentions). Power iteration in set-based SQL, damping 0.5.
4. Passages ranked by PageRank mass; optional RRF fusion with the hybrid ranking.

Additions over HippoRAG 2: real BM25 (IDF + length normalization, in SQL) alongside dense for
both facts and passages; bounded neighborhoods instead of whole-graph PPR; `as_of` time travel;
tenant isolation.

## Consequences
- One SQL call returns ranked passages with per-passage signals; any language can use it.
- Each design choice is an option, so the benchmark can ablate it (dense / lexical / hybrid / graph ± lexical seeds ± LLM filter ± fusion).
