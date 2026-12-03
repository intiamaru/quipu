-- Graph administration, ontology enforcement and ingestion.

-- ---------------------------------------------------------------------------
-- Helpers
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu.norm_key(p text) RETURNS text
LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
  SELECT btrim(regexp_replace(lower(coalesce(p, '')), '[^[:alnum:]]+', ' ', 'g'))
$$;

CREATE OR REPLACE FUNCTION quipu.graph_id(p_graph text) RETURNS bigint
LANGUAGE plpgsql STABLE AS $$
#variable_conflict use_column
DECLARE gid bigint;
BEGIN
  SELECT id INTO gid FROM quipu.graphs WHERE name = p_graph AND tenant_id = quipu.require_tenant();
  IF gid IS NULL THEN
    RAISE EXCEPTION 'quipu: graph "%" not found for tenant "%"', p_graph, quipu.current_tenant()
      USING ERRCODE = 'P0002';
  END IF;
  RETURN gid;
END $$;

-- Validate properties against a type's small schema. Returns NULL when valid,
-- else a human readable error.
CREATE OR REPLACE FUNCTION quipu.validate_properties(p_schema jsonb, p_props jsonb)
RETURNS text LANGUAGE plpgsql IMMUTABLE AS $$
#variable_conflict use_column
DECLARE
  k text; spec jsonb; v jsonb; want text; got text;
BEGIN
  IF p_schema IS NULL OR p_schema = '{}'::jsonb THEN
    RETURN NULL;
  END IF;
  FOR k, spec IN SELECT * FROM jsonb_each(p_schema) LOOP
    v := p_props -> k;
    IF v IS NULL OR v = 'null'::jsonb THEN
      IF coalesce((spec ->> 'required')::boolean, false) THEN
        RETURN format('property "%s" is required', k);
      END IF;
      CONTINUE;
    END IF;
    want := spec ->> 'type';
    got := jsonb_typeof(v);
    IF want IS NOT NULL THEN
      IF want = 'integer' THEN
        IF got <> 'number' OR (v #>> '{}')::numeric <> trunc((v #>> '{}')::numeric) THEN
          RETURN format('property "%s" must be an integer', k);
        END IF;
      ELSIF want <> got THEN
        RETURN format('property "%s" must be %s, got %s', k, want, got);
      END IF;
    END IF;
    IF spec ? 'enum' AND NOT (spec -> 'enum') @> jsonb_build_array(v) THEN
      RETURN format('property "%s" must be one of %s', k, spec -> 'enum');
    END IF;
  END LOOP;
  RETURN NULL;
END $$;

-- ---------------------------------------------------------------------------
-- Triggers: tsvector maintenance + ontology enforcement
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu._tsv_trigger() RETURNS trigger
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE cfg regconfig;
BEGIN
  SELECT text_config INTO cfg FROM quipu.graphs WHERE id = NEW.graph_id;
  IF TG_TABLE_NAME = 'chunks' THEN
    NEW.tsv := to_tsvector(cfg, NEW.content);
  ELSIF TG_TABLE_NAME = 'entities' THEN
    NEW.tsv := setweight(to_tsvector(cfg, NEW.name), 'A')
            || setweight(to_tsvector(cfg, coalesce(NEW.description, '')), 'C');
  ELSIF TG_TABLE_NAME = 'relations' THEN
    NEW.tsv := to_tsvector(cfg, coalesce(NEW.fact, NEW.type));
  END IF;
  RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS tsv ON quipu.chunks;
CREATE TRIGGER tsv BEFORE INSERT OR UPDATE OF content ON quipu.chunks
  FOR EACH ROW EXECUTE FUNCTION quipu._tsv_trigger();
DROP TRIGGER IF EXISTS tsv ON quipu.entities;
CREATE TRIGGER tsv BEFORE INSERT OR UPDATE OF name, description ON quipu.entities
  FOR EACH ROW EXECUTE FUNCTION quipu._tsv_trigger();
DROP TRIGGER IF EXISTS tsv ON quipu.relations;
CREATE TRIGGER tsv BEFORE INSERT OR UPDATE OF fact ON quipu.relations
  FOR EACH ROW EXECUTE FUNCTION quipu._tsv_trigger();

CREATE OR REPLACE FUNCTION quipu._entity_ontology() RETURNS trigger
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE mode text; schema jsonb; err text;
BEGIN
  NEW.key := coalesce(nullif(NEW.key, ''), quipu.norm_key(NEW.name));
  IF NEW.key = '' THEN
    RAISE EXCEPTION 'quipu: entity name must contain letters or digits' USING ERRCODE = '22023';
  END IF;
  SELECT ontology_mode INTO mode FROM quipu.graphs WHERE id = NEW.graph_id;
  SELECT properties INTO schema FROM quipu.entity_types
   WHERE graph_id = NEW.graph_id AND name = NEW.type;
  IF NOT FOUND THEN
    IF mode = 'strict' THEN
      RAISE EXCEPTION 'quipu: entity type "%" is not in this graph''s ontology', NEW.type
        USING ERRCODE = '23514';
    END IF;
    INSERT INTO quipu.entity_types (tenant_id, graph_id, name)
    VALUES (NEW.tenant_id, NEW.graph_id, NEW.type) ON CONFLICT DO NOTHING;
  ELSE
    err := quipu.validate_properties(schema, NEW.properties);
    IF err IS NOT NULL THEN
      RAISE EXCEPTION 'quipu: entity "%" (%): %', NEW.name, NEW.type, err USING ERRCODE = '23514';
    END IF;
  END IF;
  NEW.updated_at := now();
  RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS ontology ON quipu.entities;
CREATE TRIGGER ontology BEFORE INSERT OR UPDATE OF type, name, properties ON quipu.entities
  FOR EACH ROW EXECUTE FUNCTION quipu._entity_ontology();

CREATE OR REPLACE FUNCTION quipu._relation_ontology() RETURNS trigger
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE mode text; rt quipu.relation_types; st text; tt text; err text;
BEGIN
  IF NEW.type LIKE '\_%' THEN   -- system relations (_same_as) bypass the ontology
    RETURN NEW;
  END IF;
  SELECT ontology_mode INTO mode FROM quipu.graphs WHERE id = NEW.graph_id;
  SELECT * INTO rt FROM quipu.relation_types WHERE graph_id = NEW.graph_id AND name = NEW.type;
  IF NOT FOUND THEN
    IF mode = 'strict' THEN
      RAISE EXCEPTION 'quipu: relation type "%" is not in this graph''s ontology', NEW.type
        USING ERRCODE = '23514';
    END IF;
    INSERT INTO quipu.relation_types (tenant_id, graph_id, name)
    VALUES (NEW.tenant_id, NEW.graph_id, NEW.type) ON CONFLICT DO NOTHING;
    RETURN NEW;
  END IF;
  IF cardinality(rt.source_types) > 0 OR cardinality(rt.target_types) > 0 THEN
    SELECT type INTO st FROM quipu.entities WHERE id = NEW.source_id;
    SELECT type INTO tt FROM quipu.entities WHERE id = NEW.target_id;
    IF cardinality(rt.source_types) > 0 AND NOT st = ANY (rt.source_types) THEN
      RAISE EXCEPTION 'quipu: relation "%" cannot start at a "%"', NEW.type, st USING ERRCODE = '23514';
    END IF;
    IF cardinality(rt.target_types) > 0 AND NOT tt = ANY (rt.target_types) THEN
      RAISE EXCEPTION 'quipu: relation "%" cannot end at a "%"', NEW.type, tt USING ERRCODE = '23514';
    END IF;
  END IF;
  err := quipu.validate_properties(rt.properties, NEW.properties);
  IF err IS NOT NULL THEN
    RAISE EXCEPTION 'quipu: relation "%": %', NEW.type, err USING ERRCODE = '23514';
  END IF;
  RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS ontology ON quipu.relations;
CREATE TRIGGER ontology BEFORE INSERT OR UPDATE OF type, source_id, target_id, properties ON quipu.relations
  FOR EACH ROW EXECUTE FUNCTION quipu._relation_ontology();

-- ---------------------------------------------------------------------------
-- Tenant & graph administration
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu.create_tenant(p_id text, p_name text DEFAULT NULL)
RETURNS text LANGUAGE plpgsql AS $$
#variable_conflict use_column
BEGIN
  PERFORM set_config('quipu.tenant', p_id, true);
  IF quipu.current_tenant() IS DISTINCT FROM p_id THEN
    RAISE EXCEPTION 'quipu: this role is pinned to tenant "%"', quipu.current_tenant()
      USING ERRCODE = '42501';
  END IF;
  INSERT INTO quipu.tenants (id, name) VALUES (p_id, coalesce(p_name, p_id))
  ON CONFLICT (id) DO NOTHING;
  RETURN p_id;
END $$;

-- Pin a database role to a tenant (hard isolation). Run as the quipu owner.
CREATE OR REPLACE FUNCTION quipu.bind_role(p_role name, p_tenant text)
RETURNS void LANGUAGE sql AS $$
  INSERT INTO quipu.tenant_roles (role_name, tenant_id) VALUES (p_role, p_tenant)
  ON CONFLICT (role_name) DO UPDATE SET tenant_id = excluded.tenant_id;
$$;

-- Vector indexes are created per graph as partial HNSW indexes over a typed cast.
-- That lets every graph pick its own embedding model/dimension, and a graph's search
-- walks an index that holds only its own vectors: no filtered-ANN recall loss, no
-- cross-tenant noise, and dropping a graph drops its indexes.
CREATE OR REPLACE FUNCTION quipu._create_vector_indexes(p_graph_id bigint, p_dim int)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, quipu AS $$
#variable_conflict use_column
DECLARE t text;
BEGIN
  IF p_dim > 2000 THEN
    RETURN;  -- pgvector HNSW limit for vector; larger dims fall back to exact search
  END IF;
  FOREACH t IN ARRAY ARRAY['chunks', 'entities', 'relations'] LOOP
    EXECUTE format(
      'CREATE INDEX IF NOT EXISTS %I ON quipu.%I USING hnsw ((embedding::vector(%s)) vector_cosine_ops) WHERE graph_id = %s',
      format('%s_emb_g%s', t, p_graph_id), t, p_dim, p_graph_id);
  END LOOP;
END $$;

CREATE OR REPLACE FUNCTION quipu._drop_vector_indexes(p_graph_id bigint)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, quipu AS $$
#variable_conflict use_column
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['chunks', 'entities', 'relations'] LOOP
    EXECUTE format('DROP INDEX IF EXISTS quipu.%I', format('%s_emb_g%s', t, p_graph_id));
  END LOOP;
END $$;

CREATE OR REPLACE FUNCTION quipu.create_graph(
  p_name text,
  p_embedding_dim int,
  p_ontology jsonb DEFAULT NULL,
  p_ontology_mode text DEFAULT 'open',
  p_text_config regconfig DEFAULT 'english',
  p_settings jsonb DEFAULT '{}'
) RETURNS bigint LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint;
BEGIN
  INSERT INTO quipu.graphs (tenant_id, name, embedding_dim, ontology_mode, text_config, settings)
  VALUES (quipu.require_tenant(), p_name, p_embedding_dim, p_ontology_mode, p_text_config, p_settings)
  RETURNING id INTO gid;
  PERFORM quipu._create_vector_indexes(gid, p_embedding_dim);
  IF p_ontology IS NOT NULL THEN
    PERFORM quipu.set_ontology(p_name, p_ontology, p_ontology_mode);
  END IF;
  RETURN gid;
END $$;

CREATE OR REPLACE FUNCTION quipu.drop_graph(p_name text) RETURNS void
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint := quipu.graph_id(p_name);
BEGIN
  DELETE FROM quipu.graphs WHERE id = gid;
  PERFORM quipu._drop_vector_indexes(gid);
END $$;

-- Ontology document:
-- {"entities": [{"name": "Person", "description": "...", "properties": {...}}],
--  "relations": [{"name": "works_at", "source": ["Person"], "target": ["Company"],
--                 "properties": {...}, "symmetric": false}]}
CREATE OR REPLACE FUNCTION quipu.set_ontology(p_graph text, p_ontology jsonb, p_mode text DEFAULT NULL)
RETURNS jsonb LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint := quipu.graph_id(p_graph); e jsonb; r jsonb;
BEGIN
  FOR e IN SELECT * FROM jsonb_array_elements(coalesce(p_ontology -> 'entities', '[]')) LOOP
    INSERT INTO quipu.entity_types (graph_id, name, description, properties)
    VALUES (gid, e ->> 'name', e ->> 'description', coalesce(e -> 'properties', '{}'))
    ON CONFLICT (graph_id, name) DO UPDATE
      SET description = excluded.description, properties = excluded.properties;
  END LOOP;
  FOR r IN SELECT * FROM jsonb_array_elements(coalesce(p_ontology -> 'relations', '[]')) LOOP
    INSERT INTO quipu.relation_types (graph_id, name, description, source_types, target_types,
                                      properties, is_symmetric)
    VALUES (gid, r ->> 'name', r ->> 'description',
            ARRAY(SELECT jsonb_array_elements_text(coalesce(r -> 'source', '[]'))),
            ARRAY(SELECT jsonb_array_elements_text(coalesce(r -> 'target', '[]'))),
            coalesce(r -> 'properties', '{}'), coalesce((r ->> 'symmetric')::boolean, false))
    ON CONFLICT (graph_id, name) DO UPDATE
      SET description = excluded.description, source_types = excluded.source_types,
          target_types = excluded.target_types, properties = excluded.properties,
          is_symmetric = excluded.is_symmetric;
  END LOOP;
  IF p_mode IS NOT NULL THEN
    UPDATE quipu.graphs SET ontology_mode = p_mode WHERE id = gid;
  END IF;
  RETURN quipu.get_ontology(p_graph);
END $$;

CREATE OR REPLACE FUNCTION quipu.get_ontology(p_graph text) RETURNS jsonb
LANGUAGE sql STABLE AS $$
  SELECT jsonb_build_object(
    'mode', g.ontology_mode,
    'entities', coalesce((SELECT jsonb_agg(jsonb_build_object(
        'name', name, 'description', description, 'properties', properties) ORDER BY name)
      FROM quipu.entity_types WHERE graph_id = g.id), '[]'),
    'relations', coalesce((SELECT jsonb_agg(jsonb_build_object(
        'name', name, 'description', description, 'source', source_types,
        'target', target_types, 'properties', properties, 'symmetric', is_symmetric) ORDER BY name)
      FROM quipu.relation_types WHERE graph_id = g.id AND name NOT LIKE '\_%'), '[]'))
  FROM quipu.graphs g WHERE g.id = quipu.graph_id(p_graph)
$$;

-- ---------------------------------------------------------------------------
-- Ingestion: one JSON document in, everything upserted. Any language can call it.
-- {
--   "external_id": "doc-1", "title": "...", "metadata": {...},
--   "chunks": [{
--     "content": "...", "embedding": [...], "metadata": {...},
--     "entities":  [{"name": "Ada", "type": "Person", "description": "...",
--                    "properties": {...}, "embedding": [...]}],
--     "relations": [{"source": "Ada", "source_type": "Person", "type": "works_at",
--                    "target": "Acme", "target_type": "Company", "fact": "Ada works at Acme",
--                    "properties": {...}, "embedding": [...], "weight": 1,
--                    "valid_from": "2020-01-01", "valid_to": null}]
--   }]
-- }
-- Relation endpoints resolve against the chunk's entities by name (and type when given),
-- then against existing entities. Unknown endpoints are created with type "Entity"
-- (open mode only).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu._upsert_entity(
  p_gid bigint, p_type text, p_name text, p_description text, p_props jsonb, p_embedding vector
) RETURNS bigint LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE eid bigint;
BEGIN
  INSERT INTO quipu.entities AS e (graph_id, type, key, name, description, properties, embedding)
  VALUES (p_gid, p_type, quipu.norm_key(p_name), p_name, nullif(p_description, ''),
          coalesce(p_props, '{}'), p_embedding)
  ON CONFLICT (graph_id, type, key) DO UPDATE SET
    description = CASE
      WHEN excluded.description IS NULL THEN e.description
      WHEN e.description IS NULL THEN excluded.description
      WHEN position(excluded.description IN e.description) > 0 THEN e.description
      ELSE left(e.description || ' | ' || excluded.description, 2000) END,
    properties = e.properties || excluded.properties,
    embedding  = coalesce(e.embedding, excluded.embedding)
  RETURNING id INTO eid;
  RETURN eid;
END $$;

CREATE OR REPLACE FUNCTION quipu._resolve_entity(p_gid bigint, p_name text, p_type text)
RETURNS bigint LANGUAGE sql STABLE AS $$
  SELECT id FROM quipu.entities
   WHERE graph_id = p_gid AND key = quipu.norm_key(p_name)
     AND (p_type IS NULL OR type = p_type)
   ORDER BY (type = 'Entity'), id LIMIT 1
$$;

CREATE OR REPLACE FUNCTION quipu.ingest(p_graph text, p_doc jsonb) RETURNS jsonb
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE
  gid bigint := quipu.graph_id(p_graph);
  did bigint; cid bigint; eid bigint; sid bigint; tid bigint; rid bigint;
  c jsonb; e jsonb; r jsonb; ord int := 0;
  local_ids jsonb;  -- normalized name -> entity id, per chunk
  n_chunks int := 0; n_entities int := 0; n_relations int := 0; n_expired int := 0;
  rel_type text; is_sym boolean; vf timestamptz; vt timestamptz;
BEGIN
  INSERT INTO quipu.documents AS d (graph_id, external_id, title, metadata)
  VALUES (gid, coalesce(p_doc ->> 'external_id', md5(p_doc::text)), p_doc ->> 'title',
          coalesce(p_doc -> 'metadata', '{}'))
  ON CONFLICT (graph_id, external_id) DO UPDATE
    SET title = coalesce(excluded.title, d.title), metadata = d.metadata || excluded.metadata
  RETURNING id INTO did;

  FOR c IN SELECT * FROM jsonb_array_elements(coalesce(p_doc -> 'chunks', '[]')) LOOP
    ord := coalesce((c ->> 'ord')::int, ord);
    INSERT INTO quipu.chunks AS ch (graph_id, document_id, ord, content, metadata, embedding)
    VALUES (gid, did, ord, c ->> 'content', coalesce(c -> 'metadata', '{}'),
            (c ->> 'embedding')::vector)
    ON CONFLICT (document_id, ord) DO UPDATE
      SET content = excluded.content, metadata = excluded.metadata,
          embedding = coalesce(excluded.embedding, ch.embedding)
    RETURNING id INTO cid;
    n_chunks := n_chunks + 1;
    ord := ord + 1;
    local_ids := '{}';

    FOR e IN SELECT * FROM jsonb_array_elements(coalesce(c -> 'entities', '[]')) LOOP
      CONTINUE WHEN quipu.norm_key(e ->> 'name') = '';
      eid := quipu._upsert_entity(gid, coalesce(e ->> 'type', 'Entity'), e ->> 'name',
                                  e ->> 'description', e -> 'properties', (e ->> 'embedding')::vector);
      local_ids := local_ids || jsonb_build_object(quipu.norm_key(e ->> 'name'), eid);
      INSERT INTO quipu.mentions (graph_id, entity_id, chunk_id) VALUES (gid, eid, cid)
      ON CONFLICT (entity_id, chunk_id) DO UPDATE SET count = quipu.mentions.count + 1;
      n_entities := n_entities + 1;
    END LOOP;

    FOR r IN SELECT * FROM jsonb_array_elements(coalesce(c -> 'relations', '[]')) LOOP
      CONTINUE WHEN quipu.norm_key(r ->> 'source') = '' OR quipu.norm_key(r ->> 'target') = '';
      sid := coalesce((local_ids ->> quipu.norm_key(r ->> 'source'))::bigint,
                      quipu._resolve_entity(gid, r ->> 'source', r ->> 'source_type'));
      IF sid IS NULL THEN
        sid := quipu._upsert_entity(gid, coalesce(r ->> 'source_type', 'Entity'), r ->> 'source',
                                    NULL, NULL, NULL);
      END IF;
      tid := coalesce((local_ids ->> quipu.norm_key(r ->> 'target'))::bigint,
                      quipu._resolve_entity(gid, r ->> 'target', r ->> 'target_type'));
      IF tid IS NULL THEN
        tid := quipu._upsert_entity(gid, coalesce(r ->> 'target_type', 'Entity'), r ->> 'target',
                                    NULL, NULL, NULL);
      END IF;
      CONTINUE WHEN sid = tid;
      -- Endpoints mentioned in a chunk count as mentions of that chunk.
      INSERT INTO quipu.mentions (graph_id, entity_id, chunk_id)
      VALUES (gid, sid, cid), (gid, tid, cid) ON CONFLICT DO NOTHING;

      rel_type := coalesce(r ->> 'type', 'related_to');
      SELECT is_symmetric INTO is_sym FROM quipu.relation_types WHERE graph_id = gid AND name = rel_type;
      IF coalesce(is_sym, false) AND sid > tid THEN
        SELECT tid, sid INTO sid, tid;
      END IF;
      vf := (r ->> 'valid_from')::timestamptz;
      vt := (r ->> 'valid_to')::timestamptz;

      -- Temporal supersession: a relation marked "exclusive" replaces the live relation
      -- of the same type from the same source (e.g. lives_in, ceo_of).
      IF coalesce((r ->> 'exclusive')::boolean, false) THEN
        UPDATE quipu.relations SET expired_at = now(),
               valid_to = coalesce(valid_to, vf, now())
         WHERE graph_id = gid AND source_id = sid AND type = rel_type
           AND target_id <> tid AND expired_at IS NULL;
        GET DIAGNOSTICS n_expired = ROW_COUNT;
      END IF;

      INSERT INTO quipu.relations AS rel (graph_id, type, source_id, target_id, fact, properties,
                                          weight, embedding, valid_from, valid_to)
      VALUES (gid, rel_type, sid, tid, r ->> 'fact', coalesce(r -> 'properties', '{}'),
              coalesce((r ->> 'weight')::float8, 1.0), (r ->> 'embedding')::vector, vf, vt)
      ON CONFLICT (graph_id, source_id, type, target_id) WHERE expired_at IS NULL DO UPDATE SET
        weight     = rel.weight + excluded.weight,
        properties = rel.properties || excluded.properties,
        fact       = coalesce(rel.fact, excluded.fact),
        embedding  = coalesce(rel.embedding, excluded.embedding),
        valid_from = coalesce(rel.valid_from, excluded.valid_from),
        valid_to   = coalesce(excluded.valid_to, rel.valid_to)
      RETURNING id INTO rid;
      INSERT INTO quipu.relation_sources (graph_id, relation_id, chunk_id) VALUES (gid, rid, cid)
      ON CONFLICT DO NOTHING;
      n_relations := n_relations + 1;
    END LOOP;
  END LOOP;

  RETURN jsonb_build_object('document_id', did, 'chunks', n_chunks, 'entities', n_entities,
                            'relations', n_relations, 'expired', n_expired);
END $$;

CREATE OR REPLACE FUNCTION quipu.delete_document(p_graph text, p_external_id text)
RETURNS boolean LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint := quipu.graph_id(p_graph); n int;
BEGIN
  DELETE FROM quipu.documents WHERE graph_id = gid AND external_id = p_external_id;
  GET DIAGNOSTICS n = ROW_COUNT;
  -- Relations that lost all their supporting chunks go too; orphan entities as well.
  DELETE FROM quipu.relations r WHERE r.graph_id = gid AND r.type NOT LIKE '\_%'
     AND NOT EXISTS (SELECT 1 FROM quipu.relation_sources s WHERE s.relation_id = r.id);
  DELETE FROM quipu.entities e WHERE e.graph_id = gid
     AND NOT EXISTS (SELECT 1 FROM quipu.mentions m WHERE m.entity_id = e.id)
     AND NOT EXISTS (SELECT 1 FROM quipu.relations r
                      WHERE (r.source_id = e.id OR r.target_id = e.id) AND r.type NOT LIKE '\_%');
  RETURN n > 0;
END $$;

-- Synonymy edges (HippoRAG-style): connect entities whose embeddings are near-identical,
-- so "J. R. R. Tolkien" and "Tolkien" share PageRank mass. Runs per graph after ingest.
CREATE OR REPLACE FUNCTION quipu.link_synonyms(
  p_graph text, p_threshold float8 DEFAULT 0.85, p_k int DEFAULT 10, p_only_new boolean DEFAULT true
) RETURNS int LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint := quipu.graph_id(p_graph); dim int; n int;
BEGIN
  SELECT embedding_dim INTO dim FROM quipu.graphs WHERE id = gid;
  PERFORM set_config('hnsw.ef_search', greatest(40, p_k * 2)::text, true);
  EXECUTE format($q$
    INSERT INTO quipu.relations (graph_id, type, source_id, target_id, weight)
    SELECT %1$s, '_same_as', least(a.id, b.id), greatest(a.id, b.id), max(b.sim)
    FROM quipu.entities a
    CROSS JOIN LATERAL (
      SELECT x.id, 1 - (x.embedding::vector(%2$s) <=> a.embedding::vector(%2$s)) AS sim
      FROM quipu.entities x
      WHERE x.graph_id = %1$s AND x.embedding IS NOT NULL
      ORDER BY x.embedding::vector(%2$s) <=> a.embedding::vector(%2$s)
      LIMIT %3$s
    ) b
    WHERE a.graph_id = %1$s AND a.embedding IS NOT NULL AND b.id <> a.id AND b.sim >= %4$s
      AND (NOT %5$L OR NOT EXISTS (SELECT 1 FROM quipu.relations r
             WHERE r.source_id = a.id AND r.type = '_same_as'))
    GROUP BY least(a.id, b.id), greatest(a.id, b.id)
    ON CONFLICT (graph_id, source_id, type, target_id) WHERE expired_at IS NULL DO NOTHING
  $q$, gid, dim, p_k + 1, p_threshold, p_only_new);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;

CREATE OR REPLACE FUNCTION quipu.stats(p_graph text) RETURNS jsonb
LANGUAGE sql STABLE AS $$
  SELECT jsonb_build_object(
    'documents', (SELECT count(*) FROM quipu.documents WHERE graph_id = g.id),
    'chunks',    (SELECT count(*) FROM quipu.chunks WHERE graph_id = g.id),
    'entities',  (SELECT count(*) FROM quipu.entities WHERE graph_id = g.id),
    'relations', (SELECT count(*) FROM quipu.relations WHERE graph_id = g.id
                    AND expired_at IS NULL AND type NOT LIKE '\_%'),
    'synonyms',  (SELECT count(*) FROM quipu.relations WHERE graph_id = g.id AND type = '_same_as'),
    'expired',   (SELECT count(*) FROM quipu.relations WHERE graph_id = g.id AND expired_at IS NOT NULL),
    'mentions',  (SELECT count(*) FROM quipu.mentions WHERE graph_id = g.id))
  FROM (SELECT quipu.graph_id(p_graph) AS id) g
$$;

-- Bulk loads: drop a graph's vector indexes, load, rebuild once. Building an HNSW index
-- over N vectors is much faster than N incremental inserts.
CREATE OR REPLACE FUNCTION quipu.begin_bulk_load(p_graph text) RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM quipu._drop_vector_indexes(quipu.graph_id(p_graph));
END $$;

CREATE OR REPLACE FUNCTION quipu.end_bulk_load(p_graph text) RETURNS jsonb
LANGUAGE plpgsql AS $$
DECLARE gid bigint := quipu.graph_id(p_graph); dim int;
BEGIN
  SELECT embedding_dim INTO dim FROM quipu.graphs WHERE id = gid;
  PERFORM quipu._create_vector_indexes(gid, dim);
  RETURN quipu.refresh_stats(p_graph);
END $$;
