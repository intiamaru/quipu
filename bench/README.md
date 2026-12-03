# Benchmark

Multi-hop passage retrieval on HippoRAG 2's splits: MuSiQue, 2WikiMultihopQA and HotpotQA, 1,000
questions each, with the full distractor corpora (11,656 / 6,119 / 9,811 passages). Same
questions and corpora as the HippoRAG 2 paper (arXiv:2502.14802), so its published numbers
(`published.json`) are directly comparable for a given embedder.

```bash
# data (osunlp/HippoRAG_v2 on Hugging Face)
python -c "from huggingface_hub import hf_hub_download as d; import shutil
for n in ['musique','2wikimultihopqa','hotpotqa']:
    for s in ['','_corpus']: shutil.copy(d('osunlp/HippoRAG_v2', f'{n}{s}.json', repo_type='dataset'), f'bench/data/{n}{s}.json')"

python bench/extract_corpus.py musique --workers 16      # LLM extraction, cached and resumable
python bench/run.py build musique                        # embed + ingest into Postgres
python bench/run.py eval musique --configs bm25,dense,hybrid,hipporag2,graph
```

Metric: recall@k = the fraction of a question's gold (supporting) passages in the top k,
averaged over questions (HippoRAG 2's metric). QA: EM/F1 of a reader given the top 5 passages.

Configs (`bench/run.py`):

| Name | What it is |
|---|---|
| `bm25` | BM25 over passages (in SQL) |
| `dense` | dense passage retrieval, same embedder as every other config |
| `hybrid` | RRF of BM25 + dense |
| `hipporag2` | HippoRAG 2 as published: dense fact linking (top 5), dense passage seeds × 0.05, PPR damping 0.5, synonym threshold 0.8 |
| `graph` | quipu default: hybrid (BM25 + dense) fact and passage seeds, then the same PPR |
| `graph_fuse` | `graph` RRF-fused with `hybrid` |

Results: [`RESULTS.md`](RESULTS.md).
