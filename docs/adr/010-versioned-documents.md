# ADR-010: Versioned documents (the graph as a system of record)

**Status:** accepted, 2026-12-03

## Context
The first real user (an agent "second brain") wants the graph to be the single source of truth,
not an index over files: a person must be able to ask "what was written yesterday", read a note
as it was on a date, and edit notes without losing history.

## Decision
- `put_document(graph, payload, author)`: create or replace a document as a new version. The
  full source text goes into `quipu.revisions` (RLS like every tenant table).
- On replace, the old chunks are deleted first; facts the new version still yields keep their
  row and `created_at`; facts nothing supports any more get `expired_at` (not deleted).
- `remove_document` keeps history: a `delete` revision, facts expired.
- Reads: `get_document(graph, id, as_of)`, `document_history`, `list_documents(where, since)`,
  and `changes(graph, since, until)`: document revisions plus facts added/expired in a window.
- Client `Graph.put` reuses the stored extraction of every unchanged chunk (keyed by chunk
  text), so an edit only calls the LLM for the passages it touched. Without this, LLM output
  varies run to run and every edit churned dozens of facts.
- `ingest` / `delete_document` stay as the raw, unversioned API for bulk corpora.

## Consequences
- Revisions store full text per version: fine for notes and memories, heavy for big corpora
  (use `ingest` there).
- Callers should chunk by section (headings, paragraphs) so edits stay local.
