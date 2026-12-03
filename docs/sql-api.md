# SQL API

Every function lives in the `quipu` schema and runs under row level security: call
`quipu.use_tenant('<id>')` first in each transaction (app mode), or connect as a role bound to a
tenant (role mode, `quipu.bind_role(role, tenant)`).

## Tenancy

| Function | Purpose |
|---|---|
| `create_tenant(id text, name text = NULL) → text` | Create a tenant (and switch to it for this transaction) |
| `use_tenant(id text, local bool = true) → text` | Set the tenant for this transaction (`local=false`: session) |
| `current_tenant() → text` | Effective tenant: the pinned one in role mode, else the setting |
| `bind_role(role name, tenant text)` | Owner only: pin a database role to a tenant |
| `grant_app(role name)` | Owner only: grant an application role what it needs |

## Graphs and ontologies

| Function | Purpose |
|---|---|
| `create_graph(name, embedding_dim, ontology jsonb = NULL, mode = 'open', text_config = 'english', settings = '{}') → bigint` | New graph with its own HNSW indexes |
| `drop_graph(name)` | Delete a graph and its indexes |
| `set_ontology(graph, ontology jsonb, mode = NULL) → jsonb` | Upsert entity/relation types |
| `get_ontology(graph) → jsonb` | Current ontology |
| `stats(graph) → jsonb` | Counts |
| `refresh_stats(graph) → jsonb` | Recompute BM25 corpus statistics (after bulk loads) |
| `link_synonyms(graph, threshold = 0.85, k = 10, only_new = true) → int` | Add `_same_as` edges between near-identical entities |
| `begin_bulk_load(graph)` / `end_bulk_load(graph) → jsonb` | Drop the graph's vector indexes for a large load, then rebuild them once and refresh statistics |

Ontology document:

```json
{"entities": [{"name": "Person", "description": "...",
               "properties": {"born": {"type": "integer", "required": false},
                              "role": {"enum": ["ceo", "cto"]}}}],
 "relations": [{"name": "works_at", "source": ["Person"], "target": ["Company"],
                "properties": {}, "symmetric": false}]}
```

Property `type`: string, number, integer, boolean, array, object.

## Writing

`ingest(graph, doc jsonb) → jsonb` upserts a document in one transaction:

```json
{"external_id": "doc-1", "title": "...", "metadata": {},
 "chunks": [{"content": "...", "embedding": [0.1, ...], "metadata": {},
   "entities": [{"name": "Ada Lovelace", "type": "Person", "description": "...",
                 "properties": {}, "embedding": [...]}],
   "relations": [{"source": "Ada Lovelace", "source_type": "Person", "type": "worked_with",
                  "target": "Charles Babbage", "target_type": "Person",
                  "fact": "Ada Lovelace worked with Charles Babbage", "embedding": [...],
                  "weight": 1, "properties": {}, "valid_from": "1833-01-01", "valid_to": null,
                  "exclusive": false}]}]}
```

- Entities are identified by (graph, type, normalized name). Re-ingesting merges descriptions and properties.
- Relations are unique per live (source, type, target); repeated evidence adds to `weight`.
- `"exclusive": true` expires the live relation of the same type from the same source to another target (e.g. `lives_in`). Expired relations keep their history.
- Symmetric relation types store one edge per pair.

`delete_document(graph, external_id) → bool` deletes a document, then the facts and entities nothing else supports.

## Reading

| Function | Returns |
|---|---|
| `retrieve(graph, query text, embedding vector = NULL, options jsonb = '{}')` | `chunk_id, document_id, external_id, title, content, score, rank, signals` |
| `search_chunks(graph, query, embedding, k = 10, mode = 'hybrid')` | passages |
| `search_facts(graph, query, embedding, k = 10, mode = 'hybrid')` | `relation_id, score, source, type, target, fact` |
| `search_entities(graph, query, embedding, k = 10, mode = 'hybrid')` | `entity_id, score, type, name, description` |
| `neighbors(graph, entity_name, limit = 50)` | live relations in and out of an entity |
| `context(graph, chunk_ids bigint[], max_facts = 50) → jsonb` | facts supported by those passages, in passage order |

`retrieve` options:

| Option | Default | Meaning |
|---|---|---|
| `mode` | `graph` | `graph`, `hybrid`, `dense`, `lexical` |
| `k` | 10 | passages returned |
| `fact_k` | 10 | facts retrieved to seed the graph |
| `link_k` | 5 | seed entities kept |
| `passage_weight` | 0.05 | weight of passage seeds relative to entity seeds |
| `seed_pool` | 200 | passages used as seeds |
| `damping` | 0.5 | PageRank damping |
| `hops`, `max_nodes` | 3, 50000 | neighborhood bounds |
| `lexical` | true | use BM25 alongside dense for seeds |
| `fuse` | false | RRF-fuse the PageRank ranking with the hybrid ranking |
| `as_of` | – | evaluate the graph as known at that time |
| `entities` | – | entity names recognized in the query (linked by name) |
| `fact_ids` | – | facts chosen by the caller (e.g. after an LLM filter); replaces fact search |

`mode: graph` uses temp tables, so it needs a writable session (not a read-only hot standby).
