"""quipu benchmark: build the graph for a dataset, then evaluate retrieval configs.

  python bench/run.py build musique --embedder BAAI/bge-base-en-v1.5
  python bench/run.py eval  musique --embedder BAAI/bge-base-en-v1.5 --n 1000 --configs dense,graph

Recall@k = fraction of a question's gold passages in the top k (HippoRAG 2's metric).
Only passages with a cached extraction are in the graph; `--complete-only` restricts the
questions to those whose own passages are all extracted (for dev runs while extraction runs).
"""
import argparse
import hashlib
import json
import os
import re
import string
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import dict_row

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from datasets import load  # noqa: E402

from quipu import install  # noqa: E402
from quipu.embed import SentenceTransformerEmbedder, to_pgvector  # noqa: E402

DSN = os.environ.get("QUIPU_BENCH_DSN", "postgresql://app:app@localhost:5434/quipu")
ADMIN_DSN = os.environ.get("QUIPU_ADMIN_DSN", "postgresql://quipu:quipu@localhost:5434/quipu")
CACHE = HERE / "cache"
TENANT = "bench"

CONFIGS = {
    # passage-only baselines
    "bm25":        {"mode": "lexical"},
    "dense":       {"mode": "dense"},
    "hybrid":      {"mode": "hybrid"},
    # HippoRAG 2 as published: dense fact linking, dense passage seeds, no lexical, no LLM filter here
    "hipporag2":   {"mode": "graph", "lexical": False, "fact_k": 5, "link_k": 5, "passage_weight": 0.05},
    # quipu default: hybrid (BM25 + dense) for facts and passage seeds
    "graph":       {"mode": "graph"},
    "graph_fuse":  {"mode": "graph", "fuse": True},
    "graph_llm":   {"mode": "graph", "llm_filter": True},
    "hipporag2_llm": {"mode": "graph", "lexical": False, "fact_k": 5, "link_k": 5, "passage_weight": 0.05,
                      "llm_filter": True},
    "dense_rerank": {"mode": "dense", "rerank": "BAAI/bge-reranker-base"},
    "graph_rerank": {"mode": "graph", "rerank": "BAAI/bge-reranker-base"},
}


def embtag(model):
    return re.sub(r"[^a-z0-9]+", "_", model.lower().split("/")[-1])[:24]


def gname(dataset, model):
    return f"{dataset}__{embtag(model)}"


class EmbCache:
    """text -> vector, persisted per model so ablations never re-embed."""

    def __init__(self, model):
        self.model = model
        self.path = CACHE / f"emb_{embtag(model)}.npz"
        self.vec, self.idx = None, {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=True)
            self.vec = z["vec"]
            self.idx = {t: i for i, t in enumerate(z["keys"])}
        self._emb = None

    @property
    def emb(self):
        if self._emb is None:
            self._emb = SentenceTransformerEmbedder(self.model, batch_size=128)
        return self._emb

    def get(self, texts, kind="passage"):
        keys = [f"{kind}\x00{t}" for t in texts]
        missing = sorted({k for k in keys if k not in self.idx})
        if missing:
            t0 = time.time()
            new = []
            for i in range(0, len(missing), 4096):
                part = missing[i:i + 4096]
                new.extend(self.emb.embed([k.split("\x00", 1)[1] for k in part], kind))
                print(f"  embedded {min(i + 4096, len(missing))}/{len(missing)} {kind} ({time.time() - t0:.0f}s)", flush=True)
            new = np.asarray(new, dtype=np.float32)
            base = 0 if self.vec is None else len(self.vec)
            self.vec = new if self.vec is None else np.vstack([self.vec, new])
            for j, k in enumerate(missing):
                self.idx[k] = base + j
            self.save()
        return [self.vec[self.idx[k]] for k in keys]

    def save(self):
        keys = np.empty(len(self.idx), dtype=object)
        for k, i in self.idx.items():
            keys[i] = k
        np.savez(self.path, vec=self.vec, keys=keys)


def load_extractions(dataset):
    ex = {}
    p = CACHE / f"extract_{dataset}.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                d = json.loads(line)
                ex[d["pid"]] = d
            except Exception:
                pass
    return ex


def connect():
    c = psycopg.connect(DSN, row_factory=dict_row, autocommit=True)
    c.execute("SET client_min_messages = warning")
    return c


def build(dataset, model, resume=False):
    with psycopg.connect(ADMIN_DSN) as a:  # install once; re-running takes table locks
        if not a.execute("SELECT to_regclass('quipu.meta')").fetchone()[0]:
            install(a, app_role="app")
    qs, passages = load(dataset)
    ex = load_extractions(dataset)
    pids = [k for k in passages if k in ex]
    print(f"{dataset}: {len(pids)}/{len(passages)} passages extracted", flush=True)
    ec = EmbCache(model)
    texts = [f"{passages[k]['title']}\n{passages[k]['text']}" for k in pids]
    pvec = dict(zip(pids, ec.get(texts, "passage")))
    names = sorted({e["name"] for k in pids for e in ex[k]["entities"]} |
                   {r[s] for k in pids for r in ex[k]["relations"] for s in ("source", "target")})
    facts = sorted({r["fact"] for k in pids for r in ex[k]["relations"]})
    nvec = dict(zip(names, ec.get(names, "entity")))
    fvec = dict(zip(facts, ec.get(facts, "fact")))
    dim = len(next(iter(pvec.values())))
    g = gname(dataset, model)
    c = connect()
    with c.transaction():
        c.execute("SELECT quipu.create_tenant(%s)", (TENANT,))
        c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
        exists = c.execute("SELECT 1 FROM quipu.graphs WHERE name = %s", (g,)).fetchone()
        if exists and not resume:
            c.execute("SELECT quipu.drop_graph(%s)", (g,))
        if not exists or not resume:
            c.execute("SELECT quipu.create_graph(%s, %s)", (g, dim))
            c.execute("SELECT quipu.begin_bulk_load(%s)", (g,))
        else:
            done = {r["external_id"] for r in c.execute(
                "SELECT external_id FROM quipu.documents WHERE graph_id = quipu.graph_id(%s)", (g,)).fetchall()}
            pids = [k for k in pids if k not in done]
            print(f"  resuming: {len(done)} already ingested, {len(pids)} to go", flush=True)
    t0 = time.time()
    B = 200
    for i in range(0, len(pids), B):
        with c.transaction():
            c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
            for k in pids[i:i + B]:
                e = ex[k]
                ents = {x["name"].lower(): x for x in e["entities"]}
                for r in e["relations"]:
                    for s in ("source", "target"):
                        if r[s].lower() not in ents:
                            ents[r[s].lower()] = {"name": r[s], "type": r.get(f"{s}_type", "Entity")}
                            r[f"{s}_type"] = ents[r[s].lower()]["type"]
                payload = {"external_id": k, "title": passages[k]["title"], "chunks": [{
                    "content": f"{passages[k]['title']}\n{passages[k]['text']}",
                    "embedding": pvec[k].tolist(),
                    "entities": [{"name": x["name"], "type": x["type"], "embedding": nvec[x["name"]].tolist()}
                                 for x in ents.values()],
                    "relations": [{**r, "embedding": fvec[r["fact"]].tolist()} for r in e["relations"]],
                }]}
                c.execute("SELECT quipu.ingest(%s, %s)", (g, json.dumps(payload)))
        print(f"  ingested {min(i + B, len(pids))}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    with c.transaction():
        c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
        t1 = time.time()
        c.execute("SET LOCAL maintenance_work_mem = '1GB'")
        c.execute("SELECT quipu.end_bulk_load(%s)", (g,))
        print(f"  vector indexes built ({time.time() - t1:.0f}s)", flush=True)
    with c.transaction():
        c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
        t1 = time.time()
        n = c.execute("SELECT quipu.link_synonyms(%s, 0.8, 10, false) AS n", (g,)).fetchone()["n"]
        print(f"  synonym edges {n} ({time.time() - t1:.0f}s)", flush=True)
        c.execute("SELECT quipu.refresh_stats(%s)", (g,))
        print("  stats", c.execute("SELECT quipu.stats(%s) AS s", (g,)).fetchone()["s"], flush=True)
    c.execute("ANALYZE")
    print(f"built {g} in {time.time() - t0:.0f}s", flush=True)


def norm_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, golds):
    best = 0.0
    for g in golds:
        p, t = norm_answer(pred).split(), norm_answer(g).split()
        common = Counter(p) & Counter(t)
        ns = sum(common.values())
        if ns == 0:
            continue
        pr, rc = ns / len(p), ns / len(t)
        best = max(best, 2 * pr * rc / (pr + rc))
    return best


def em(pred, golds):
    return float(any(norm_answer(pred) == norm_answer(g) for g in golds))


def evaluate(dataset, model, n, configs, complete_only, workers, qa=False, reader="haiku", tag=""):
    qs, passages = load(dataset, n)
    ex = load_extractions(dataset)
    if complete_only:
        qs = [q for q in qs if all(g in ex for g in q["gold"])]
    g = gname(dataset, model)
    ec = EmbCache(model)
    qvecs = ec.get([q["question"] for q in qs], "query")
    results = {}
    for name in configs:
        opts = dict(CONFIGS[name]) if name in CONFIGS else json.loads(name)
        cname = name if name in CONFIGS else opts.pop("_name", name)
        opts.setdefault("k", 5)
        llm_filter = opts.pop("llm_filter", False)
        rerank = opts.pop("rerank", None)
        if rerank:
            from quipu.embed import CrossEncoderReranker
            reranker = CrossEncoderReranker(rerank)
            k_out = opts["k"]
            opts["k"] = max(opts["k"], 30)

        def one(i):
            c = connect()
            try:
                q = qs[i]
                o = dict(opts)
                if llm_filter:
                    o["fact_ids"] = filter_facts(c, g, q["question"], to_pgvector(qvecs[i]), reader)
                    if not o["fact_ids"]:
                        o.pop("fact_ids")
                t = time.time()
                with c.transaction():
                    c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
                    rows = c.execute("SELECT external_id, content FROM quipu.retrieve(%s, %s, %s::vector, %s)",
                                     (g, q["question"], to_pgvector(qvecs[i]), json.dumps(o))).fetchall()
                return [r["external_id"] for r in rows], [r["content"] for r in rows], time.time() - t
            finally:
                c.close()

        t0 = time.time()
        with ThreadPoolExecutor(workers) as pool:
            outs = list(pool.map(one, range(len(qs))))
        if rerank:  # rerank in the main thread (one model, batched per question)
            new = []
            for q, (ids, texts, lat) in zip(qs, outs):
                t = time.time()
                sc = reranker.scores(q["question"], texts)
                order = sorted(range(len(ids)), key=lambda j: -sc[j])[:k_out]
                new.append(([ids[j] for j in order], [texts[j] for j in order], lat + time.time() - t))
            outs = new
            opts["rerank"] = rerank
        r2 = np.mean([len(set(o[0][:2]) & set(q["gold"])) / len(q["gold"]) for o, q in zip(outs, qs)])
        r5 = np.mean([len(set(o[0][:5]) & set(q["gold"])) / len(q["gold"]) for o, q in zip(outs, qs)])
        lat = sorted(o[2] for o in outs)
        res = {"recall@2": round(100 * r2, 1), "recall@5": round(100 * r5, 1), "n": len(qs),
               "p50_ms": round(1000 * lat[len(lat) // 2]), "p95_ms": round(1000 * lat[int(len(lat) * .95) - 1]),
               "options": opts, "llm_filter": llm_filter}
        if qa:
            res.update(answer_all(qs, outs, reader, workers))
        results[cname] = res
        print(f"{dataset} {cname:14s} R@2 {res['recall@2']:5.1f}  R@5 {res['recall@5']:5.1f}  "
              f"p50 {res['p50_ms']}ms p95 {res['p95_ms']}ms" +
              (f"  EM {res['em']:.1f} F1 {res['f1']:.1f}" if qa else "") + f"  ({time.time() - t0:.0f}s)", flush=True)
    out = CACHE / f"results_{dataset}_{embtag(model)}{tag}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(results)
    out.write_text(json.dumps(old, indent=1))
    return results


_llm = {}


def llm(model):
    if model not in _llm:
        from quipu.llm import ClaudeCodeLLM
        _llm[model] = ClaudeCodeLLM(model, timeout=300)
    return _llm[model]


def filter_facts(c, g, question, qv, reader, k=20):
    from quipu.llm import parse_json
    with c.transaction():
        c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
        facts = c.execute("SELECT * FROM quipu.search_facts(%s, %s, %s::vector, %s, 'dense')",
                          (g, question, qv, k)).fetchall()
    if not facts:
        return []
    listing = "\n".join(f"{i}. ({f['source']}, {f['type']}, {f['target']})" for i, f in enumerate(facts))
    prompt = (f"Question: {question}\n\nCandidate facts:\n{listing}\n\nSelect the facts that are relevant to "
              f"answering the question, directly or as a step in a multi-hop chain. Reply with JSON only: "
              f'{{"keep": [indices]}} (at most 5, most relevant first; [] if none).')
    try:
        keep = parse_json(llm(reader).complete(prompt, max_tokens=200)).get("keep", [])
        return [facts[i]["relation_id"] for i in keep if isinstance(i, int) and 0 <= i < len(facts)]
    except Exception:
        return []


QA_PROMPT = """Answer the question using the passages. Think briefly, then give the final answer as a
short phrase (an entity, date, number or yes/no), on the last line, prefixed with "Answer: ".

{passages}

Question: {question}"""


def answer_all(qs, outs, reader, workers):
    def one(i):
        ctx = "\n\n".join(f"Wikipedia Title: {t}" for t in outs[i][1][:5])
        try:
            reply = llm(reader).complete(QA_PROMPT.format(passages=ctx, question=qs[i]["question"]), max_tokens=400)
        except Exception:
            return ""
        m = re.findall(r"Answer:\s*(.+)", reply)
        return (m[-1] if m else reply.strip().splitlines()[-1] if reply.strip() else "").strip()

    with ThreadPoolExecutor(workers) as pool:
        preds = list(pool.map(one, range(len(qs))))
    return {"em": round(100 * np.mean([em(p, q["answers"]) for p, q in zip(preds, qs)]), 1),
            "f1": round(100 * np.mean([f1(p, q["answers"]) for p, q in zip(preds, qs)]), 1),
            "preds": preds[:20]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("dataset")
    ap.add_argument("--embedder", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--configs", default="bm25,dense,hybrid,hipporag2,graph,graph_fuse")
    ap.add_argument("--complete-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--reader", default="haiku")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.dataset, a.embedder, a.resume)
    else:
        cfgs = [x for x in re.split(r",(?![^{]*})", a.configs) if x]
        evaluate(a.dataset, a.embedder, a.n, cfgs, a.complete_only, a.workers, a.qa, a.reader, a.tag)
