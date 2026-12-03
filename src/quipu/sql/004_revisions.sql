-- quipu 004: versioned documents.
--
-- put_document / remove_document make the graph usable as a system of record (agent memory,
-- knowledge bases people edit): every write keeps a revision with the full text, facts that a
-- new version no longer supports are expired (not deleted), and changes() answers "what was
-- written or learned between two dates". ingest / delete_document stay as the raw, unversioned API.

ALTER TABLE quipu.documents ADD COLUMN IF NOT EXISTS version int NOT NULL DEFAULT 0;
ALTER TABLE quipu.documents ADD COLUMN IF NOT EXISTS updated_at timestamptz;

CREATE TABLE IF NOT EXISTS quipu.revisions (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id   text NOT NULL DEFAULT quipu.current_tenant() REFERENCES quipu.tenants(id) ON DELETE CASCADE,
  graph_id    bigint NOT NULL REFERENCES quipu.graphs(id) ON DELETE CASCADE,
  external_id text NOT NULL,
  version     int NOT NULL,
  change      text NOT NULL CHECK (change IN ('create', 'update', 'delete')),
  title       text,
  metadata    jsonb NOT NULL DEFAULT '{}',
  content     text,
  author      text,
  changed_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
  UNIQUE (graph_id, external_id, version)
);
CREATE INDEX IF NOT EXISTS revisions_time_idx ON quipu.revisions (graph_id, changed_at);

ALTER TABLE quipu.revisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE quipu.revisions FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON quipu.revisions;
CREATE POLICY tenant_isolation ON quipu.revisions
  USING (tenant_id = quipu.current_tenant()) WITH CHECK (tenant_id = quipu.current_tenant());

-- Expire live facts that no chunk supports any more (kept for as_of queries and the change log).
CREATE OR REPLACE FUNCTION quipu._expire_unsupported(p_gid bigint) RETURNS int
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE n int;
BEGIN
  UPDATE quipu.relations r SET expired_at = clock_timestamp()
   WHERE r.graph_id = p_gid AND r.expired_at IS NULL AND r.type NOT LIKE '\_%'
     AND NOT EXISTS (SELECT 1 FROM quipu.relation_sources s WHERE s.relation_id = r.id);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;

-- Create or replace a document as a new version. p_doc is the ingest payload plus
-- "text": the full source text kept in the revision (defaults to the chunks joined).
-- Facts still supported by the new version keep their identity and created_at.
CREATE OR REPLACE FUNCTION quipu.put_document(p_graph text, p_doc jsonb, p_author text DEFAULT NULL)
RETURNS jsonb LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE
  gid bigint := quipu.graph_id(p_graph);
  xid text := p_doc ->> 'external_id';
  did bigint; ver int; res jsonb; n_exp int; body text;
BEGIN
  IF xid IS NULL OR xid = '' THEN
    RAISE EXCEPTION 'put_document needs an external_id' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  SELECT id, version INTO did, ver FROM quipu.documents WHERE graph_id = gid AND external_id = xid
    FOR UPDATE;
  IF did IS NOT NULL THEN
    DELETE FROM quipu.chunks WHERE document_id = did;      -- mentions + fact sources cascade
  END IF;
  res := quipu.ingest(p_graph, p_doc);
  n_exp := quipu._expire_unsupported(gid);
  ver := coalesce(ver, 0) + 1;
  UPDATE quipu.documents
     SET version = ver, updated_at = clock_timestamp(), title = p_doc ->> 'title',
         metadata = coalesce(p_doc -> 'metadata', '{}')
   WHERE graph_id = gid AND external_id = xid;
  body := coalesce(p_doc ->> 'text',
                   (SELECT string_agg(c ->> 'content', E'\n\n')
                      FROM jsonb_array_elements(coalesce(p_doc -> 'chunks', '[]')) c));
  INSERT INTO quipu.revisions (graph_id, external_id, version, change, title, metadata, content, author)
  VALUES (gid, xid, ver, CASE WHEN ver = 1 THEN 'create' ELSE 'update' END, p_doc ->> 'title',
          coalesce(p_doc -> 'metadata', '{}'), body, p_author);
  RETURN res || jsonb_build_object('version', ver, 'expired_facts', n_exp);
END $$;

-- Remove a document, keeping its history: revision 'delete', its facts expired.
CREATE OR REPLACE FUNCTION quipu.remove_document(p_graph text, p_external_id text,
                                                 p_author text DEFAULT NULL)
RETURNS boolean LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint := quipu.graph_id(p_graph); did bigint; ver int; t text; m jsonb;
BEGIN
  SELECT id, version, title, metadata INTO did, ver, t, m FROM quipu.documents
   WHERE graph_id = gid AND external_id = p_external_id FOR UPDATE;
  IF did IS NULL THEN RETURN false; END IF;
  DELETE FROM quipu.documents WHERE id = did;
  PERFORM quipu._expire_unsupported(gid);
  INSERT INTO quipu.revisions (graph_id, external_id, version, change, title, metadata, author)
  VALUES (gid, p_external_id, ver + 1, 'delete', t, m, p_author);
  RETURN true;
END $$;

-- A document as it was at p_as_of (default: now). Returns nothing if it didn't exist then.
CREATE OR REPLACE FUNCTION quipu.get_document(p_graph text, p_external_id text,
                                              p_as_of timestamptz DEFAULT NULL)
RETURNS TABLE (external_id text, version int, title text, metadata jsonb, content text,
               author text, changed_at timestamptz)
LANGUAGE sql STABLE AS $$
  SELECT r.external_id, r.version, r.title, r.metadata, r.content, r.author, r.changed_at
    FROM quipu.revisions r
   WHERE r.graph_id = quipu.graph_id(p_graph) AND r.external_id = p_external_id
     AND r.changed_at <= coalesce(p_as_of, 'infinity')
   ORDER BY r.version DESC LIMIT 1
$$;

-- Hide the delete marker: a deleted document has no current content.
CREATE OR REPLACE FUNCTION quipu.document_history(p_graph text, p_external_id text)
RETURNS SETOF quipu.revisions LANGUAGE sql STABLE AS $$
  SELECT * FROM quipu.revisions
   WHERE graph_id = quipu.graph_id(p_graph) AND external_id = p_external_id
   ORDER BY version
$$;

-- Current documents, optionally filtered by metadata containment and last change time.
CREATE OR REPLACE FUNCTION quipu.list_documents(p_graph text, p_where jsonb DEFAULT NULL,
                                                p_since timestamptz DEFAULT NULL,
                                                p_until timestamptz DEFAULT NULL)
RETURNS TABLE (external_id text, title text, metadata jsonb, version int,
               created_at timestamptz, updated_at timestamptz)
LANGUAGE sql STABLE AS $$
  SELECT d.external_id, d.title, d.metadata, d.version, d.created_at, coalesce(d.updated_at, d.created_at)
    FROM quipu.documents d
   WHERE d.graph_id = quipu.graph_id(p_graph)
     AND (p_where IS NULL OR d.metadata @> p_where)
     AND coalesce(d.updated_at, d.created_at) >= coalesce(p_since, '-infinity')
     AND coalesce(d.updated_at, d.created_at) <  coalesce(p_until, 'infinity')
   ORDER BY coalesce(d.updated_at, d.created_at) DESC
$$;

-- Everything that changed in a window: document revisions and facts added or expired.
-- kind: 'document' | 'fact'; change: create/update/delete for documents, added/expired for facts.
CREATE OR REPLACE FUNCTION quipu.changes(p_graph text, p_since timestamptz,
                                         p_until timestamptz DEFAULT NULL)
RETURNS TABLE (at timestamptz, kind text, change text, ref text, title text, detail jsonb)
LANGUAGE sql STABLE AS $$
  WITH g AS (SELECT quipu.graph_id(p_graph) AS gid),
  w AS (SELECT p_since AS lo, coalesce(p_until, 'infinity'::timestamptz) AS hi)
  SELECT r.changed_at, 'document', r.change, r.external_id, r.title,
         jsonb_build_object('version', r.version, 'metadata', r.metadata, 'author', r.author)
    FROM quipu.revisions r, g, w
   WHERE r.graph_id = g.gid AND r.changed_at >= w.lo AND r.changed_at < w.hi
  UNION ALL
  SELECT ev.at, 'fact', ev.change, s.name, rel.type,
         jsonb_build_object('source', s.name, 'type', rel.type, 'target', o.name, 'fact', rel.fact,
                            'documents', (SELECT jsonb_agg(DISTINCT d.external_id)
                                            FROM quipu.relation_sources rs
                                            JOIN quipu.chunks c ON c.id = rs.chunk_id
                                            JOIN quipu.documents d ON d.id = c.document_id
                                           WHERE rs.relation_id = rel.id))
    FROM quipu.relations rel
    CROSS JOIN g CROSS JOIN w
    CROSS JOIN LATERAL (VALUES (rel.created_at, 'added'), (rel.expired_at, 'expired')) ev(at, change)
    JOIN quipu.entities s ON s.id = rel.source_id
    JOIN quipu.entities o ON o.id = rel.target_id
   WHERE rel.graph_id = g.gid AND rel.type NOT LIKE '\_%'
     AND ev.at >= w.lo AND ev.at < w.hi
  ORDER BY 1
$$;

INSERT INTO quipu.meta (key, value) VALUES ('version', '0.1.1')
ON CONFLICT (key) DO UPDATE SET value = excluded.value;
