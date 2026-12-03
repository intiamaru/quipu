-- Retrieval: BM25, dense ANN, fact retrieval, personalized PageRank, fused retrieve().
-- Node encoding inside PageRank: entity id = +id, chunk id = -id.

-- Older _ppr signatures (pre-0.1.0 development builds).
DROP FUNCTION IF EXISTS quipu._ppr(bigint, bigint[], float8[], float8, int, int, int, float8, timestamptz);
DROP FUNCTION IF EXISTS quipu._ppr(bigint, bigint[], float8[], float8, int, int, int, float8, timestamptz, int);

-- ---------------------------------------------------------------------------
-- Corpus statistics for BM25 (N, average document length per table)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu.refresh_stats(p_graph text) RETURNS jsonb
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE gid bigint := quipu.graph_id(p_graph); s jsonb; t text;
BEGIN
  SELECT jsonb_build_object(
    'chunks',    (SELECT jsonb_build_object('n', count(*), 'avgdl', coalesce(avg(length(tsv)), 1))
                    FROM quipu.chunks WHERE graph_id = gid),
    'relations', (SELECT jsonb_build_object('n', count(*), 'avgdl', coalesce(avg(length(tsv)), 1))
                    FROM quipu.relations WHERE graph_id = gid AND expired_at IS NULL),
    'entities',  (SELECT jsonb_build_object('n', count(*), 'avgdl', coalesce(avg(length(tsv)), 1))
                    FROM quipu.entities WHERE graph_id = gid),
    'at', now())
  INTO s;
  UPDATE quipu.graphs SET settings = settings || jsonb_build_object('stats', s) WHERE id = gid;

  -- BM25 document frequencies per lexeme.
  DELETE FROM quipu.term_stats WHERE graph_id = gid;
  FOREACH t IN ARRAY ARRAY['chunks', 'relations', 'entities'] LOOP
    EXECUTE format($q$INSERT INTO quipu.term_stats (graph_id, tbl, lexeme, df)
      SELECT %1$s, %2$L, word, ndoc FROM ts_stat('SELECT tsv FROM quipu.%2$I WHERE graph_id = %1$s %3$s')$q$,
      gid, t, CASE WHEN t = 'relations' THEN 'AND expired_at IS NULL' ELSE '' END);
  END LOOP;

  -- Entity degree = passages mentioning it + live relations touching it.
  DELETE FROM quipu.entity_degree WHERE graph_id = gid;
  INSERT INTO quipu.entity_degree (graph_id, entity_id, degree)
  SELECT gid, id, sum(c)::int FROM (
    SELECT entity_id AS id, count(*) AS c FROM quipu.mentions WHERE graph_id = gid GROUP BY 1
    UNION ALL
    SELECT source_id, count(*) FROM quipu.relations WHERE graph_id = gid AND expired_at IS NULL GROUP BY 1
    UNION ALL
    SELECT target_id, count(*) FROM quipu.relations WHERE graph_id = gid AND expired_at IS NULL GROUP BY 1
  ) x GROUP BY id;
  RETURN s;
END $$;

-- Okapi BM25 over a quipu table's tsv column (chunks | relations | entities).
-- Candidates come from the GIN index (OR over the query's lexemes), are pre-ranked with
-- ts_rank, and the top p_pool are rescored with true BM25 (IDF + length normalization).
CREATE OR REPLACE FUNCTION quipu._bm25(
  p_gid bigint, p_table text, p_query text, p_k int,
  p_pool int DEFAULT 1000, p_k1 float8 DEFAULT 1.2, p_b float8 DEFAULT 0.75
) RETURNS TABLE (id bigint, score float8)
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE
  cfg regconfig; st jsonb; n float8; avgdl float8; terms text[]; sel text[]; tsq tsquery;
  idf jsonb := '{}'; t text; df bigint; live text := ''; have_stats boolean;
BEGIN
  SELECT text_config, settings -> 'stats' -> p_table INTO cfg, st FROM quipu.graphs WHERE graphs.id = p_gid;
  SELECT array_agg(DISTINCT lexeme) INTO terms FROM unnest(to_tsvector(cfg, coalesce(p_query, '')));
  IF terms IS NULL THEN
    RETURN;
  END IF;
  IF p_table = 'relations' THEN
    live := ' AND expired_at IS NULL';
  END IF;
  have_stats := st IS NOT NULL AND EXISTS (SELECT 1 FROM quipu.term_stats ts
                                           WHERE ts.graph_id = p_gid AND ts.tbl = p_table);
  IF have_stats THEN
    n := (st ->> 'n')::float8; avgdl := greatest((st ->> 'avgdl')::float8, 1);
    SELECT coalesce(jsonb_object_agg(x, coalesce(ts.df, 0)), '{}') INTO idf
    FROM unnest(terms) x LEFT JOIN quipu.term_stats ts
      ON ts.graph_id = p_gid AND ts.tbl = p_table AND ts.lexeme = x;
  ELSE
    EXECUTE format('SELECT count(*)::float8, coalesce(avg(length(tsv)), 1)::float8 FROM quipu.%I WHERE graph_id = $1%s', p_table, live)
      INTO n, avgdl USING p_gid;
    FOREACH t IN ARRAY terms LOOP
      EXECUTE format('SELECT count(*) FROM quipu.%I WHERE graph_id = $1 AND tsv @@ to_tsquery(''simple'', $2)%s', p_table, live)
        INTO df USING p_gid, quote_literal(t);
      idf := idf || jsonb_build_object(t, df);
    END LOOP;
  END IF;
  -- Candidates come from selective terms only (a term in >5% of documents can rescore a
  -- candidate but not nominate one), which keeps common words from scanning the corpus.
  SELECT array_agg(x) INTO sel FROM unnest(terms) x WHERE (idf ->> x)::float8 <= greatest(0.05 * n, 20);
  IF sel IS NULL THEN
    SELECT array_agg(x ORDER BY (idf ->> x)::float8) INTO sel FROM (SELECT x FROM unnest(terms) x
      ORDER BY (idf ->> x)::float8 LIMIT 1) y;
  END IF;
  SELECT jsonb_object_agg(x, ln(1 + (n - (idf ->> x)::float8 + 0.5) / ((idf ->> x)::float8 + 0.5)))
    INTO idf FROM unnest(terms) x;
  tsq := to_tsquery('simple', array_to_string(ARRAY(SELECT quote_literal(x) FROM unnest(sel) x), ' | '));
  RETURN QUERY EXECUTE format($q$
    WITH cand AS (
      SELECT c.id, c.tsv FROM quipu.%I c
      WHERE c.graph_id = $1 AND c.tsv @@ $2 %s
      ORDER BY ts_rank(c.tsv, $2) DESC LIMIT $3
    )
    SELECT cand.id, sum((($4 ->> u.lexeme)::float8) * (cardinality(u.positions) * ($5 + 1))
             / (cardinality(u.positions) + $5 * (1 - $6 + $6 * length(cand.tsv) / $7)))::float8
    FROM cand, unnest(cand.tsv) u
    WHERE u.lexeme = ANY ($8)
    GROUP BY cand.id ORDER BY 2 DESC LIMIT $9
  $q$, p_table, live)
  USING p_gid, tsq, p_pool, idf, p_k1, p_b, avgdl, terms, p_k;
END $$;

-- Dense ANN over a quipu table, walking the graph's own partial HNSW index.
CREATE OR REPLACE FUNCTION quipu._dense(
  p_gid bigint, p_table text, p_embedding vector, p_k int
) RETURNS TABLE (id bigint, score float8)
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE dim int; live text := '';
BEGIN
  IF p_embedding IS NULL THEN
    RETURN;
  END IF;
  SELECT embedding_dim INTO dim FROM quipu.graphs WHERE graphs.id = p_gid;
  IF vector_dims(p_embedding) <> dim THEN
    RAISE EXCEPTION 'quipu: query embedding has % dims, graph expects %', vector_dims(p_embedding), dim
      USING ERRCODE = '22023';
  END IF;
  IF p_table = 'relations' THEN
    live := ' AND expired_at IS NULL';
  END IF;
  PERFORM set_config('hnsw.ef_search', greatest(40, least(1000, p_k * 2))::text, true);
  RETURN QUERY EXECUTE format($q$
    SELECT t.id, (1 - (t.embedding::vector(%1$s) <=> $1::vector(%1$s)))::float8
    FROM quipu.%2$I t
    WHERE t.graph_id = %3$s AND t.embedding IS NOT NULL %4$s
    ORDER BY t.embedding::vector(%1$s) <=> $1::vector(%1$s)
    LIMIT $2
  $q$, dim, p_table, p_gid, live) USING p_embedding, p_k;
END $$;

-- Reciprocal rank fusion of dense + BM25.
CREATE OR REPLACE FUNCTION quipu._hybrid(
  p_gid bigint, p_table text, p_query text, p_embedding vector, p_k int,
  p_dense boolean DEFAULT true, p_lexical boolean DEFAULT true, p_rrf_k int DEFAULT 60
) RETURNS TABLE (id bigint, score float8, dense float8, lexical float8)
LANGUAGE sql AS $$
  WITH d AS (
    SELECT x.id, x.score, row_number() OVER (ORDER BY x.score DESC) AS rk
    FROM quipu._dense(p_gid, p_table, CASE WHEN p_dense THEN p_embedding END, p_k * 3) x
  ), l AS (
    SELECT x.id, x.score, row_number() OVER (ORDER BY x.score DESC) AS rk
    FROM quipu._bm25(p_gid, p_table, CASE WHEN p_lexical THEN p_query END, p_k * 3) x
  )
  SELECT coalesce(d.id, l.id),
         (coalesce(1.0 / (p_rrf_k + d.rk), 0) + coalesce(1.0 / (p_rrf_k + l.rk), 0))::float8,
         d.score, l.score
  FROM d FULL JOIN l ON d.id = l.id
  ORDER BY 2 DESC LIMIT p_k
$$;

-- Public search helpers -------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu.search_chunks(
  p_graph text, p_query text, p_embedding vector DEFAULT NULL, p_k int DEFAULT 10,
  p_mode text DEFAULT 'hybrid'
) RETURNS TABLE (chunk_id bigint, score float8, dense float8, lexical float8, content text)
LANGUAGE sql AS $$
  SELECT h.id, h.score, h.dense, h.lexical, c.content
  FROM quipu._hybrid(quipu.graph_id(p_graph), 'chunks', p_query, p_embedding, p_k,
                     p_mode IN ('hybrid', 'dense'), p_mode IN ('hybrid', 'lexical')) h
  JOIN quipu.chunks c ON c.id = h.id
  ORDER BY h.score DESC
$$;

CREATE OR REPLACE FUNCTION quipu.search_facts(
  p_graph text, p_query text, p_embedding vector DEFAULT NULL, p_k int DEFAULT 10,
  p_mode text DEFAULT 'hybrid'
) RETURNS TABLE (relation_id bigint, score float8, source text, type text, target text, fact text)
LANGUAGE sql AS $$
  SELECT r.id, h.score, s.name, r.type, t.name, r.fact
  FROM quipu._hybrid(quipu.graph_id(p_graph), 'relations', p_query, p_embedding, p_k,
                     p_mode IN ('hybrid', 'dense'), p_mode IN ('hybrid', 'lexical')) h
  JOIN quipu.relations r ON r.id = h.id
  JOIN quipu.entities s ON s.id = r.source_id
  JOIN quipu.entities t ON t.id = r.target_id
  ORDER BY h.score DESC
$$;

CREATE OR REPLACE FUNCTION quipu.search_entities(
  p_graph text, p_query text, p_embedding vector DEFAULT NULL, p_k int DEFAULT 10,
  p_mode text DEFAULT 'hybrid'
) RETURNS TABLE (entity_id bigint, score float8, type text, name text, description text)
LANGUAGE sql AS $$
  SELECT e.id, h.score, e.type, e.name, e.description
  FROM quipu._hybrid(quipu.graph_id(p_graph), 'entities', p_query, p_embedding, p_k,
                     p_mode IN ('hybrid', 'dense'), p_mode IN ('hybrid', 'lexical')) h
  JOIN quipu.entities e ON e.id = h.id
  ORDER BY h.score DESC
$$;

-- ---------------------------------------------------------------------------
-- Personalized PageRank over the bounded neighborhood of the seeds.
-- Graph: entity--entity (relations, weight = evidence count; _same_as, weight = similarity)
--        entity--chunk  (mentions, weight 1). Treated as undirected.
-- Power iteration in set-based SQL; with damping 0.5 the error halves each step, so
-- ~15 iterations reach 1e-5 regardless of graph size.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu._ppr(
  p_gid bigint, p_nodes bigint[], p_weights float8[],
  p_damping float8 DEFAULT 0.5, p_hops int DEFAULT 3, p_max_nodes int DEFAULT 50000,
  p_max_iter int DEFAULT 20, p_tol float8 DEFAULT 1e-5, p_as_of timestamptz DEFAULT NULL,
  p_hub_degree int DEFAULT 200, p_passage_hops int DEFAULT 1
) RETURNS TABLE (node bigint, score float8)
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE
  h int; added bigint; total bigint; it int := 0; delta float8; z float8; n int;
  src int[]; dst int[]; ww float8[]; pv float8[]; s float8[]; s_new float8[]; dang int[]; dmass float8;
  t0 timestamptz := clock_timestamp();
BEGIN
  IF to_regclass('pg_temp._qn') IS NOT NULL THEN DROP TABLE pg_temp._qn; END IF;
  CREATE TEMP TABLE _qn (node bigint PRIMARY KEY, p float8 NOT NULL DEFAULT 0,
                         depth int NOT NULL DEFAULT 0, i int);
  -- Passage seeds (node < 0) start deeper, so they only expand p_passage_hops steps (into
  -- their own entities); multi-hop expansion runs from the entity seeds.
  INSERT INTO _qn (node, p, depth)
  SELECT x.n, sum(x.w), CASE WHEN x.n < 0 THEN greatest(p_hops - p_passage_hops, 0) ELSE 0 END
  FROM unnest(p_nodes, p_weights) AS x(n, w) WHERE x.w > 0 GROUP BY x.n;
  SELECT sum(p), count(*) INTO z, total FROM _qn;
  IF z IS NULL OR z = 0 THEN
    RETURN;
  END IF;
  UPDATE _qn SET p = p / z;

  -- Breadth-first expansion. Hubs (degree > p_hub_degree) are kept as nodes and receive mass,
  -- but are not expanded: their thousands of neighbors would each get a negligible share.
  FOR h IN 1 .. p_hops LOOP
    EXIT WHEN total >= p_max_nodes;
    INSERT INTO _qn (node, depth)
    SELECT DISTINCT nbs.nb, h FROM (
      SELECT r.target_id AS nb FROM _qn f
        LEFT JOIN quipu.entity_degree d ON d.entity_id = f.node
        JOIN quipu.relations r ON r.source_id = f.node
       WHERE f.depth = h - 1 AND f.node > 0 AND coalesce(d.degree, 0) <= p_hub_degree
         AND (CASE WHEN p_as_of IS NULL THEN r.expired_at IS NULL
                   ELSE r.created_at <= p_as_of AND (r.expired_at IS NULL OR r.expired_at > p_as_of) END)
      UNION ALL
      SELECT r.source_id FROM _qn f
        LEFT JOIN quipu.entity_degree d ON d.entity_id = f.node
        JOIN quipu.relations r ON r.target_id = f.node
       WHERE f.depth = h - 1 AND f.node > 0 AND coalesce(d.degree, 0) <= p_hub_degree
         AND (CASE WHEN p_as_of IS NULL THEN r.expired_at IS NULL
                   ELSE r.created_at <= p_as_of AND (r.expired_at IS NULL OR r.expired_at > p_as_of) END)
      UNION ALL
      SELECT -m.chunk_id FROM _qn f
        LEFT JOIN quipu.entity_degree d ON d.entity_id = f.node
        JOIN quipu.mentions m ON m.entity_id = f.node
       WHERE f.depth = h - 1 AND f.node > 0 AND coalesce(d.degree, 0) <= p_hub_degree
      UNION ALL
      SELECT m.entity_id FROM _qn f JOIN quipu.mentions m ON m.chunk_id = -f.node
       WHERE f.depth = h - 1 AND f.node < 0
    ) nbs
    WHERE NOT EXISTS (SELECT 1 FROM _qn q WHERE q.node = nbs.nb)
    LIMIT greatest(p_max_nodes - total, 0);
    GET DIAGNOSTICS added = ROW_COUNT;
    total := total + added;
    EXIT WHEN added = 0;
  END LOOP;
  RAISE DEBUG 'quipu ppr: bfs % nodes in % ms', total, round(extract(epoch from clock_timestamp() - t0) * 1000);
  t0 := clock_timestamp();

  -- Dense indices 1..n, then the undirected, out-weight-normalized edge list as arrays.
  UPDATE _qn SET i = q.rn FROM (SELECT node, row_number() OVER (ORDER BY node) AS rn FROM _qn) q
   WHERE _qn.node = q.node;
  ANALYZE _qn;
  SELECT count(*), array_agg(p ORDER BY i) INTO n, pv FROM _qn;
  WITH e AS (
    SELECT na.i AS a, nb.i AS b, r.weight AS w
      FROM _qn na JOIN quipu.relations r ON r.source_id = na.node JOIN _qn nb ON nb.node = r.target_id
     WHERE na.node > 0 AND r.graph_id = p_gid
       AND (CASE WHEN p_as_of IS NULL THEN r.expired_at IS NULL
                 ELSE r.created_at <= p_as_of AND (r.expired_at IS NULL OR r.expired_at > p_as_of) END)
    UNION ALL
    SELECT na.i, nb.i, 1.0::float8
      FROM _qn na JOIN quipu.mentions m ON m.entity_id = na.node JOIN _qn nb ON nb.node = -m.chunk_id
     WHERE na.node > 0
  ), u AS (SELECT a, b, w FROM e UNION ALL SELECT b, a, w FROM e),
  g AS (SELECT a, b, sum(w) AS w FROM u GROUP BY a, b),
  nrm AS (SELECT a, b, w / sum(w) OVER (PARTITION BY a) AS w FROM g)
  SELECT array_agg(a), array_agg(b), array_agg(w) INTO src, dst, ww FROM nrm;
  SELECT array_agg(q.i) INTO dang FROM _qn q
   WHERE src IS NULL OR NOT (q.i = ANY (src));
  RAISE DEBUG 'quipu ppr: % edges in % ms', coalesce(cardinality(src), 0), round(extract(epoch from clock_timestamp() - t0) * 1000);
  t0 := clock_timestamp();

  -- Power iteration on arrays. Mass on dangling nodes returns to the seeds.
  s := pv;
  FOR it IN 1 .. p_max_iter LOOP
    SELECT coalesce(sum(s[d]), 0) INTO dmass FROM unnest(dang) d;
    WITH flow AS (
      SELECT x.d, sum(s[x.a] * x.w) AS m FROM unnest(src, dst, ww) AS x(a, d, w) GROUP BY x.d
    )
    SELECT array_agg((1 - p_damping) * pv[g.i] + p_damping * (coalesce(f.m, 0) + dmass * pv[g.i]) ORDER BY g.i)
      INTO s_new
      FROM generate_series(1, n) g(i) LEFT JOIN flow f ON f.d = g.i;
    SELECT sum(abs(a - b)) INTO delta FROM unnest(s_new, s) AS y(a, b);
    s := s_new;
    EXIT WHEN delta < p_tol;
  END LOOP;
  RAISE DEBUG 'quipu ppr: % iterations in % ms', it, round(extract(epoch from clock_timestamp() - t0) * 1000);

  RETURN QUERY SELECT q.node, s[q.i] FROM _qn q WHERE s[q.i] > 0;
END $$;

-- ---------------------------------------------------------------------------
-- retrieve(): the main entry point.
--
-- modes:
--   dense | lexical | hybrid   plain passage retrieval (baselines)
--   graph (default)            facts + entity links seed personalized PageRank over the
--                              entity--passage graph; passages ranked by PageRank mass
--
-- options (all optional):
--   k                 passages to return                          (10)
--   fact_k            facts retrieved to seed the graph           (10)
--   link_k            seed entities kept                          (5)
--   fact_ids          pre-filtered facts (e.g. an LLM reranker kept these); overrides fact_k
--   entities          entity names recognized in the query (NER); linked by name
--   passage_weight    weight of dense passage scores in the seed vector (0.05)
--   seed_pool         passages whose dense score seeds PageRank   (200)
--   damping           PageRank damping                            (0.5)
--   hops, max_nodes   neighborhood bounds                         (3, 50000)
--   hub_degree        entities with more links are not expanded   (200)
--   passage_hops      how far passage seeds expand                (1)
--   lexical           also use BM25 for passage + fact candidates (true)
--   fuse              fuse PageRank rank with hybrid rank (RRF)   (false)
--   as_of             evaluate the graph as it was known at this time
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION quipu.retrieve(
  p_graph text, p_query text, p_embedding vector DEFAULT NULL, p_options jsonb DEFAULT '{}'
) RETURNS TABLE (chunk_id bigint, document_id bigint, external_id text, title text,
                 content text, score float8, rank int, signals jsonb)
LANGUAGE plpgsql AS $$
#variable_conflict use_column
DECLARE
  gid bigint := quipu.graph_id(p_graph);
  o jsonb := coalesce(p_options, '{}');
  mode text := coalesce(o ->> 'mode', 'graph');
  k int := coalesce((o ->> 'k')::int, 10);
  fact_k int := coalesce((o ->> 'fact_k')::int, 10);
  link_k int := coalesce((o ->> 'link_k')::int, 5);
  pw float8 := coalesce((o ->> 'passage_weight')::float8, 0.05);
  seed_pool int := coalesce((o ->> 'seed_pool')::int, 200);
  use_lex boolean := coalesce((o ->> 'lexical')::boolean, true);
  as_of timestamptz := (o ->> 'as_of')::timestamptz;
  nodes bigint[]; weights float8[];
BEGIN
  IF mode IN ('dense', 'lexical', 'hybrid') THEN
    RETURN QUERY
      SELECT c.id, d.id, d.external_id, d.title, c.content, h.score,
             (row_number() OVER (ORDER BY h.score DESC))::int,
             jsonb_build_object('dense', h.dense, 'lexical', h.lexical)
      FROM quipu._hybrid(gid, 'chunks', p_query, p_embedding, k,
                         mode IN ('hybrid', 'dense'), mode IN ('hybrid', 'lexical')) h
      JOIN quipu.chunks c ON c.id = h.id JOIN quipu.documents d ON d.id = c.document_id
      ORDER BY h.score DESC;
    RETURN;
  END IF;
  IF mode <> 'graph' THEN
    RAISE EXCEPTION 'quipu: unknown retrieve mode "%"', mode USING ERRCODE = '22023';
  END IF;

  IF to_regclass('pg_temp._qseed') IS NOT NULL THEN DROP TABLE pg_temp._qseed; END IF;
  CREATE TEMP TABLE _qseed (node bigint, w float8, src text);

  -- 1. Facts -> entity seeds. Score normalized to [0,1] within the retrieved set.
  IF o ? 'fact_ids' THEN
    INSERT INTO _qseed
    SELECT unnest(ARRAY[r.source_id, r.target_id]), 1.0, 'fact'
    FROM quipu.relations r
    WHERE r.graph_id = gid AND r.id IN (SELECT jsonb_array_elements_text(o -> 'fact_ids')::bigint);
  ELSE
    INSERT INTO _qseed
    WITH f AS (
      SELECT h.id, h.score FROM quipu._hybrid(gid, 'relations', p_query, p_embedding, fact_k,
                                              true, use_lex) h
    ), fn AS (
      SELECT f.id, CASE WHEN max(f.score) OVER () = min(f.score) OVER () THEN 1.0
                   ELSE (f.score - min(f.score) OVER ()) / (max(f.score) OVER () - min(f.score) OVER ())
                   END AS s FROM f
    )
    SELECT unnest(ARRAY[r.source_id, r.target_id]), fn.s, 'fact'
    FROM fn JOIN quipu.relations r ON r.id = fn.id WHERE r.type NOT LIKE '\_%';
  END IF;

  -- 2. Entities named in the query (client-side NER), linked by normalized name.
  IF o ? 'entities' THEN
    INSERT INTO _qseed
    SELECT e.id, 1.0, 'ner' FROM quipu.entities e
    WHERE e.graph_id = gid
      AND e.key IN (SELECT quipu.norm_key(x) FROM jsonb_array_elements_text(o -> 'entities') x);
  END IF;

  -- Average per entity, then divide by the entity's passage count (specificity, like IDF),
  -- keep the top link_k.
  INSERT INTO _qseed
  SELECT s.node, s.w, 'entity' FROM (
    SELECT q.node, avg(q.w) / greatest(1, (SELECT count(*) FROM quipu.mentions m
                                             WHERE m.entity_id = q.node)) AS w
    FROM _qseed q WHERE q.src IN ('fact', 'ner') GROUP BY q.node
    ORDER BY 2 DESC LIMIT link_k
  ) s;
  DELETE FROM _qseed WHERE src IN ('fact', 'ner');

  -- 3. Passage seeds: dense (+BM25) scores, min-max normalized, scaled by passage_weight.
  INSERT INTO _qseed
  WITH p AS (
    SELECT h.id, h.score FROM quipu._hybrid(gid, 'chunks', p_query, p_embedding, seed_pool,
                                            true, use_lex) h
  )
  SELECT -p.id, pw * CASE WHEN max(p.score) OVER () = min(p.score) OVER () THEN 1.0
                     ELSE (p.score - min(p.score) OVER ()) / (max(p.score) OVER () - min(p.score) OVER ())
                     END, 'passage'
  FROM p;

  SELECT array_agg(node), array_agg(w) INTO nodes, weights FROM _qseed WHERE w > 0;

  IF to_regclass('pg_temp._qrank') IS NOT NULL THEN DROP TABLE pg_temp._qrank; END IF;
  CREATE TEMP TABLE _qrank AS
  SELECT -x.node AS id, x.score AS ppr
  FROM quipu._ppr(gid, nodes, weights,
                  coalesce((o ->> 'damping')::float8, 0.5), coalesce((o ->> 'hops')::int, 3),
                  coalesce((o ->> 'max_nodes')::int, 50000), coalesce((o ->> 'max_iter')::int, 20),
                  coalesce((o ->> 'tol')::float8, 1e-5), as_of, coalesce((o ->> 'hub_degree')::int, 200),
                  coalesce((o ->> 'passage_hops')::int, 1)) x
  WHERE x.node < 0;

  IF coalesce((o ->> 'fuse')::boolean, false) THEN
    RETURN QUERY
      WITH pr AS (SELECT q.id, q.ppr, row_number() OVER (ORDER BY q.ppr DESC) rk FROM _qrank q),
           hy AS (SELECT h.id, h.score, row_number() OVER (ORDER BY h.score DESC) rk
                    FROM quipu._hybrid(gid, 'chunks', p_query, p_embedding, greatest(k, 50), true, use_lex) h),
           f AS (SELECT coalesce(pr.id, hy.id) AS id, pr.ppr,
                        coalesce(1.0 / (60 + pr.rk), 0) + coalesce(1.0 / (60 + hy.rk), 0) AS s
                   FROM pr FULL JOIN hy ON pr.id = hy.id)
      SELECT c.id, d.id, d.external_id, d.title, c.content, f.s::float8,
             (row_number() OVER (ORDER BY f.s DESC))::int, jsonb_build_object('ppr', f.ppr)
      FROM f JOIN quipu.chunks c ON c.id = f.id JOIN quipu.documents d ON d.id = c.document_id
      ORDER BY f.s DESC LIMIT k;
  ELSE
    RETURN QUERY
      SELECT c.id, d.id, d.external_id, d.title, c.content, q.ppr,
             (row_number() OVER (ORDER BY q.ppr DESC))::int, jsonb_build_object('ppr', q.ppr)
      FROM _qrank q JOIN quipu.chunks c ON c.id = q.id JOIN quipu.documents d ON d.id = c.document_id
      ORDER BY q.ppr DESC LIMIT k;
  END IF;
END $$;

-- Facts and entities that ground a set of retrieved passages: the context an LLM gets.
CREATE OR REPLACE FUNCTION quipu.context(
  p_graph text, p_chunk_ids bigint[], p_max_facts int DEFAULT 50
) RETURNS jsonb LANGUAGE sql STABLE AS $$
  WITH g AS (SELECT quipu.graph_id(p_graph) AS id),
  f AS (
    SELECT DISTINCT ON (r.id) r.id, s.name AS source, r.type, t.name AS target, r.fact,
           r.valid_from, r.valid_to, array_position(p_chunk_ids, rs.chunk_id) AS pos
    FROM quipu.relation_sources rs
    JOIN quipu.relations r ON r.id = rs.relation_id AND r.expired_at IS NULL
    JOIN quipu.entities s ON s.id = r.source_id JOIN quipu.entities t ON t.id = r.target_id
    WHERE rs.chunk_id = ANY (p_chunk_ids) AND rs.graph_id = (SELECT id FROM g)
    ORDER BY r.id, pos
  )
  SELECT jsonb_build_object('facts', coalesce(jsonb_agg(jsonb_build_object(
           'id', f.id, 'source', f.source, 'type', f.type, 'target', f.target, 'fact', f.fact,
           'valid_from', f.valid_from, 'valid_to', f.valid_to) ORDER BY f.pos), '[]'))
  FROM (SELECT * FROM f ORDER BY pos LIMIT p_max_facts) f
$$;

-- Neighborhood of an entity: for exploration UIs and agent tools.
CREATE OR REPLACE FUNCTION quipu.neighbors(
  p_graph text, p_entity text, p_limit int DEFAULT 50
) RETURNS TABLE (direction text, type text, entity_id bigint, entity_type text, name text, fact text,
                 valid_from timestamptz, valid_to timestamptz)
LANGUAGE sql STABLE AS $$
  WITH e AS (SELECT id FROM quipu.entities WHERE graph_id = quipu.graph_id(p_graph)
               AND key = quipu.norm_key(p_entity))
  SELECT * FROM (
    SELECT 'out', r.type, t.id, t.type, t.name, r.fact, r.valid_from, r.valid_to
      FROM quipu.relations r JOIN quipu.entities t ON t.id = r.target_id
     WHERE r.source_id IN (SELECT id FROM e) AND r.expired_at IS NULL
    UNION ALL
    SELECT 'in', r.type, s.id, s.type, s.name, r.fact, r.valid_from, r.valid_to
      FROM quipu.relations r JOIN quipu.entities s ON s.id = r.source_id
     WHERE r.target_id IN (SELECT id FROM e) AND r.expired_at IS NULL
  ) x LIMIT p_limit
$$;

-- Grant an application role what it needs. Run as the quipu owner.
CREATE OR REPLACE FUNCTION quipu.grant_app(p_role name) RETURNS void
LANGUAGE plpgsql AS $$
#variable_conflict use_column
BEGIN
  EXECUTE format('GRANT USAGE ON SCHEMA quipu TO %I', p_role);
  EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA quipu TO %I', p_role);
  EXECUTE format('REVOKE ALL ON quipu.tenant_roles FROM %I', p_role);
  EXECUTE format('REVOKE INSERT, UPDATE, DELETE ON quipu.meta FROM %I', p_role);
  EXECUTE format('GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA quipu TO %I', p_role);
  EXECUTE format('REVOKE EXECUTE ON FUNCTION quipu.bind_role(name, text) FROM %I', p_role);
  EXECUTE format('REVOKE EXECUTE ON FUNCTION quipu.grant_app(name) FROM %I', p_role);
END $$;

INSERT INTO quipu.meta (key, value) VALUES ('version', '0.1.0')
ON CONFLICT (key) DO UPDATE SET value = excluded.value;

REVOKE ALL ON quipu.tenant_roles FROM PUBLIC;
