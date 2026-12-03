# ADR-008: Compact line format for LLM extraction

**Date:** 2026-12-03 01:39 · **Status:** accepted

## Context
Extraction is the dominant cost of any GraphRAG system: one LLM call per few passages, and the
reply (entities + triples) is long. With JSON output plus entity descriptions, Haiku needed 80 s per
batch of 5 passages, which made 27k passages a 12 h job.

## Decision
The default output format is line-based:

```
#0
E: Marie Curie | Person
R: Marie Curie | born_in | Warsaw
```

The fact sentence is rebuilt from the triple (`Marie Curie born in Warsaw`), which is also what
HippoRAG 2 embeds. JSON mode (descriptions, typed properties, natural-language facts) is used
automatically when the graph's ontology declares properties, or on request.

## Consequences
- 2.2× faster per batch (37 s vs 80 s) with the same number of entities and triples: lower latency and lower token cost for every user.
- No entity descriptions in compact mode. Entities are found by name, and context comes from passages and facts.
- The parser is tolerant: unknown lines are skipped and pipes inside objects are kept.
