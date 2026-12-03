-- quipu core schema: tenants, graphs, ontologies, documents, chunks, entities, relations.
-- Requires only the `vector` extension (pgvector >= 0.5), which every major managed
-- Postgres offers (RDS, Aurora, Cloud SQL, AlloyDB, Azure, Supabase, Neon, Crunchy, Timescale).
-- No C code, no superuser at runtime, no PL other than plpgsql.

CREATE SCHEMA IF NOT EXISTS quipu;

CREATE TABLE IF NOT EXISTS quipu.meta (
  key   text PRIMARY KEY,
  value text NOT NULL
);

-- ---------------------------------------------------------------------------
-- Tenancy
-- ---------------------------------------------------------------------------
-- Two isolation modes, both enforced by row level security:
--   1. app mode:  the application sets `quipu.tenant` per transaction
--                 (SELECT quipu.use_tenant('acme')). Isolation is as strong as the
--                 app's control of its connections (same model as Supabase/PostgREST).
--   2. role mode: a database role is bound to a tenant in quipu.tenant_roles. Sessions
--                 of that role are pinned to it and cannot switch, even with raw SQL.

CREATE TABLE IF NOT EXISTS quipu.tenants (
  id         text PRIMARY KEY CHECK (id ~ '^[A-Za-z0-9_.:@-]{1,128}$'),
  name       text,
  settings   jsonb NOT NULL DEFAULT '{}',
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS quipu.tenant_roles (
  role_name  name PRIMARY KEY,
  tenant_id  text NOT NULL REFERENCES quipu.tenants(id) ON DELETE CASCADE
);

CREATE OR REPLACE FUNCTION quipu.current_tenant() RETURNS text
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, quipu AS $$
DECLARE
  pinned text;
BEGIN
  SELECT tenant_id INTO pinned FROM quipu.tenant_roles WHERE role_name = session_user;
  IF pinned IS NOT NULL THEN
    RETURN pinned;
  END IF;
  RETURN nullif(current_setting('quipu.tenant', true), '');
END $$;

CREATE OR REPLACE FUNCTION quipu.use_tenant(p_tenant text, p_local boolean DEFAULT true)
RETURNS text LANGUAGE plpgsql AS $$
BEGIN
  PERFORM set_config('quipu.tenant', p_tenant, p_local);
  RETURN quipu.current_tenant();
END $$;

CREATE OR REPLACE FUNCTION quipu.require_tenant() RETURNS text
LANGUAGE plpgsql STABLE AS $$
DECLARE t text := quipu.current_tenant();
BEGIN
  IF t IS NULL THEN
    RAISE EXCEPTION 'quipu: no tenant in context; call quipu.use_tenant(''<id>'') first'
      USING ERRCODE = '28000';
  END IF;
  RETURN t;
END $$;

-- ---------------------------------------------------------------------------
-- Graphs: a tenant owns any number of graphs, each with its own ontology,
-- embedding dimension and text search configuration.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS quipu.graphs (
  id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id       text NOT NULL DEFAULT quipu.current_tenant() REFERENCES quipu.tenants(id) ON DELETE CASCADE,
  name            text NOT NULL CHECK (name ~ '^[A-Za-z0-9_.:-]{1,128}$'),
  embedding_dim   int  NOT NULL CHECK (embedding_dim BETWEEN 1 AND 4000),
  ontology_mode   text NOT NULL DEFAULT 'open' CHECK (ontology_mode IN ('open', 'strict')),
  text_config     regconfig NOT NULL DEFAULT 'english',
  settings        jsonb NOT NULL DEFAULT '{}',
  created_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, name)
);

-- Ontology: entity and relation types. `properties` is a small schema:
--   {"born": {"type": "string", "required": true}, "status": {"enum": ["a","b"]}}
-- supported keys: type (string|number|integer|boolean|array|object), required, enum.
CREATE TABLE IF NOT EXISTS quipu.entity_types (
  tenant_id   text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id    bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  name        text NOT NULL CHECK (name ~ '^[A-Za-z_][A-Za-z0-9_]{0,63}$'),
  description text,
  properties  jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (graph_id, name)
);

CREATE TABLE IF NOT EXISTS quipu.relation_types (
  tenant_id    text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id     bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  name         text NOT NULL CHECK (name ~ '^[A-Za-z_][A-Za-z0-9_]{0,63}$'),
  description  text,
  source_types text[] NOT NULL DEFAULT '{}',   -- empty = any
  target_types text[] NOT NULL DEFAULT '{}',
  properties   jsonb NOT NULL DEFAULT '{}',
  is_symmetric boolean NOT NULL DEFAULT false,
  PRIMARY KEY (graph_id, name)
);

-- ---------------------------------------------------------------------------
-- Content
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS quipu.documents (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id   text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id    bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  external_id text NOT NULL,
  title       text,
  metadata    jsonb NOT NULL DEFAULT '{}',
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (graph_id, external_id)
);

CREATE TABLE IF NOT EXISTS quipu.chunks (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id   text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id    bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  document_id bigint NOT NULL REFERENCES quipu.documents(id) ON DELETE CASCADE,
  ord         int NOT NULL DEFAULT 0,
  content     text NOT NULL,
  metadata    jsonb NOT NULL DEFAULT '{}',
  tsv         tsvector,
  embedding   vector,
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (document_id, ord)
);
CREATE INDEX IF NOT EXISTS chunks_graph_idx ON quipu.chunks (graph_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx   ON quipu.chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS quipu.entities (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id     text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id      bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  type          text NOT NULL,
  key           text NOT NULL,               -- normalized name, the identity within (graph, type)
  name          text NOT NULL,
  description   text,
  properties    jsonb NOT NULL DEFAULT '{}',
  tsv           tsvector,
  embedding     vector,
  created_at    timestamptz NOT NULL DEFAULT now(),
  updated_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (graph_id, type, key)
);
CREATE INDEX IF NOT EXISTS entities_key_idx ON quipu.entities (graph_id, key);
CREATE INDEX IF NOT EXISTS entities_tsv_idx ON quipu.entities USING gin (tsv);

-- Relations are bi-temporal: valid_from/valid_to say when the fact held in the world,
-- created_at/expired_at say when quipu believed it. Superseded facts are expired,
-- never deleted, so "what did we know on date X" stays answerable.
CREATE TABLE IF NOT EXISTS quipu.relations (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id   text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id    bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  type        text NOT NULL,
  source_id   bigint NOT NULL REFERENCES quipu.entities(id) ON DELETE CASCADE,
  target_id   bigint NOT NULL REFERENCES quipu.entities(id) ON DELETE CASCADE,
  fact        text,                         -- natural-language statement of the triple
  properties  jsonb NOT NULL DEFAULT '{}',
  weight      float8 NOT NULL DEFAULT 1.0,
  tsv         tsvector,
  embedding   vector,
  valid_from  timestamptz,
  valid_to    timestamptz,
  created_at  timestamptz NOT NULL DEFAULT now(),
  expired_at  timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS relations_live_uq
  ON quipu.relations (graph_id, source_id, type, target_id) WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS relations_src_idx ON quipu.relations (source_id) WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS relations_dst_idx ON quipu.relations (target_id) WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS relations_tsv_idx ON quipu.relations USING gin (tsv);

-- Provenance: which chunks mention which entities, and which chunks support which facts.
CREATE TABLE IF NOT EXISTS quipu.mentions (
  tenant_id text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id  bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  entity_id bigint NOT NULL REFERENCES quipu.entities(id) ON DELETE CASCADE,
  chunk_id  bigint NOT NULL REFERENCES quipu.chunks(id) ON DELETE CASCADE,
  count     int NOT NULL DEFAULT 1,
  PRIMARY KEY (entity_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS mentions_chunk_idx ON quipu.mentions (chunk_id);

CREATE TABLE IF NOT EXISTS quipu.relation_sources (
  tenant_id   text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id    bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  relation_id bigint NOT NULL REFERENCES quipu.relations(id) ON DELETE CASCADE,
  chunk_id    bigint NOT NULL REFERENCES quipu.chunks(id) ON DELETE CASCADE,
  PRIMARY KEY (relation_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS relation_sources_chunk_idx ON quipu.relation_sources (chunk_id);

-- Derived statistics, rebuilt by quipu.refresh_stats(): BM25 document frequencies and
-- entity degrees (used to keep PageRank neighborhoods from exploding through hubs).
CREATE TABLE IF NOT EXISTS quipu.term_stats (
  tenant_id text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id  bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  tbl       text NOT NULL,
  lexeme    text NOT NULL,
  df        int NOT NULL,
  PRIMARY KEY (graph_id, tbl, lexeme)
);

CREATE TABLE IF NOT EXISTS quipu.entity_degree (
  tenant_id text NOT NULL DEFAULT quipu.current_tenant(),
  graph_id  bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  entity_id bigint PRIMARY KEY REFERENCES quipu.entities(id) ON DELETE CASCADE,
  degree    int NOT NULL
);

-- ---------------------------------------------------------------------------
-- Row level security on every tenant-owned table
-- ---------------------------------------------------------------------------
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['graphs','entity_types','relation_types','documents','chunks',
                           'entities','relations','mentions','relation_sources',
                           'term_stats','entity_degree'] LOOP
    EXECUTE format('ALTER TABLE quipu.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('ALTER TABLE quipu.%I FORCE ROW LEVEL SECURITY', t);
    EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON quipu.%I', t);
    EXECUTE format($p$CREATE POLICY tenant_isolation ON quipu.%I
                      USING (tenant_id = quipu.current_tenant())
                      WITH CHECK (tenant_id = quipu.current_tenant())$p$, t);
  END LOOP;
END $$;

-- The tenants table: a tenant sees only itself.
ALTER TABLE quipu.tenants ENABLE ROW LEVEL SECURITY;
ALTER TABLE quipu.tenants FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_self ON quipu.tenants;
CREATE POLICY tenant_self ON quipu.tenants USING (id = quipu.current_tenant());
