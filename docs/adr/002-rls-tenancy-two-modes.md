# ADR-002: Tenancy by row level security, with an app mode and a role-pinned mode

**Date:** 2026-12-03 01:22 · **Status:** accepted

## Context
Many users share one database. A bug in an application query must not leak another tenant's
graph. Options considered:

| Option | Isolation | Cost at 10k tenants | Works on managed PG |
|---|---|---|---|
| Schema per tenant | strong | 10k schemas × ~10 tables: catalog bloat, slow migrations | yes |
| Database per tenant | strongest | connection and ops cost | partly |
| `tenant_id` + app-side filters | weak (one missed WHERE leaks) | cheap | yes |
| `tenant_id` + **RLS** | enforced by Postgres on every query | cheap | yes |

## Decision
Every tenant-owned table has `tenant_id`, RLS enabled **and forced** (the table owner obeys it
too), with one policy: `tenant_id = quipu.current_tenant()`. `current_tenant()` resolves:

1. **Role mode:** if the session's role is listed in `quipu.tenant_roles`, the tenant is pinned and cannot be changed, even with raw SQL. Use it when the database is exposed to less-trusted code.
2. **App mode:** otherwise, the `quipu.tenant` setting, set per transaction with `quipu.use_tenant()`. This is the PostgREST/Supabase model: as strong as the app's control of its connections.

New rows take `tenant_id` from the context by default, and the `WITH CHECK` side of the policy
rejects writes into another tenant.

## Consequences
- Isolation holds even when application code forgets a filter (tested: other tenant sees 0 rows and can't resolve the graph name).
- Superusers and `BYPASSRLS` roles skip RLS by design. The app must connect as a normal role; the installer's `grant_app(role)` sets one up.
- `tenant_roles` is hidden from app roles; `current_tenant()` reads it as `SECURITY DEFINER`.
