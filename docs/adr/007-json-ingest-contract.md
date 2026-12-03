# ADR-007: One JSON document is the ingest contract for every language

**Date:** 2026-12-03 01:30 · **Status:** accepted

## Context
SDKs in several languages must write the same graph the same way. Re-implementing upsert,
entity resolution, mention bookkeeping and temporal supersession in each SDK would drift.

## Decision
`quipu.ingest(graph, doc jsonb)` takes a document with chunks; each chunk carries its embedding,
entities and relations (also with embeddings). The function upserts the document, chunks,
entities (by normalized name within type), mentions, relations (evidence weight accumulates),
provenance, and applies supersession. SDKs only do: chunk → extract (LLM) → embed → build JSON.

## Consequences
- Python and TypeScript SDKs share one write path; a Go or Rust SDK needs no graph logic.
- A document is one transaction: it lands fully or not at all.
- Large documents produce large JSON; the SDKs send one document per call.
