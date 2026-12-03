# ADR-004: Each graph owns its ontology, enforced by triggers, strict or open

**Date:** 2026-12-03 01:22 · **Status:** accepted

## Context
"Different users use their own graph schemas." A legal tenant wants `Contract`, `Party`,
`Clause`, `governed_by`; a support tenant wants `Customer`, `Ticket`, `Product`. Schema per
tenant as DDL (a table per type) explodes catalogs and makes every query dynamic.

## Decision
Types are rows, not tables: `entity_types` and `relation_types` per graph, each with a small
property schema (`type`, `required`, `enum`) and, for relations, allowed source/target types.
Triggers validate every write:

- **strict:** unknown types, wrong endpoint types and invalid properties are rejected.
- **open:** unknown types are registered automatically (the ontology grows from extraction) and declared types are still validated.

The same ontology is fed to the LLM extractor, so extraction follows the tenant's schema.
The Python client also pre-filters strict-mode extractions so one off-schema triple doesn't fail
a whole document.

## Consequences
- One physical schema serves any number of tenant schemas; queries stay static SQL.
- No `pg_jsonschema` dependency (it isn't on most managed providers); the validator is a small plpgsql function covering the common cases.
- Properties live in `jsonb`; GIN or expression indexes on hot properties are left to the user.
