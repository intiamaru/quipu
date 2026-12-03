"""Extract the knowledge graph for a benchmark corpus once, cached to JSONL (resumable).

usage: python bench/extract_corpus.py musique [--workers 8] [--batch 5] [--limit N]
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from datasets import load  # noqa: E402

from quipu.extract import extract  # noqa: E402
from quipu.llm import ClaudeCodeLLM  # noqa: E402

CACHE = Path(__file__).parent / "cache"


def ordered_pids(name, questions, passages):
    raw = json.loads((Path(__file__).parent / "data" / f"{name}.json").read_text())
    from datasets import pid
    order, seen = [], set()
    for q in raw:
        if name == "musique":
            ids = [pid(p["title"], p["paragraph_text"]) for p in q["paragraphs"]]
        else:
            ids = []
            for t, s in q["context"]:
                k = pid(t, " ".join(s))
                if k not in passages:
                    k = pid(t, "".join(s))
                ids.append(k)
        for k in ids:
            if k in passages and k not in seen:
                seen.add(k); order.append(k)
    order += [k for k in passages if k not in seen]
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="haiku")
    a = ap.parse_args()
    qs, passages = load(a.dataset)
    out = CACHE / f"extract_{a.dataset}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["pid"])
            except Exception:
                pass
    todo = [k for k in ordered_pids(a.dataset, qs, passages) if k not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.dataset}: {len(done)} cached, {len(todo)} to extract", flush=True)
    llm = ClaudeCodeLLM(a.model, timeout=600)
    lock = threading.Lock()
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    t0 = time.time(); n = 0; empty = 0
    with out.open("a") as f, ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(extract, llm, [f"{passages[k]['title']}\n{passages[k]['text']}" for k in b]): b
                for b in batches}
        for fu in as_completed(futs):
            b = futs[fu]
            try:
                res = fu.result()
            except Exception as e:
                print("batch failed:", str(e)[:200], flush=True)
                continue
            with lock:
                for k, ex in zip(b, res):
                    if not ex.entities:
                        empty += 1
                        continue  # leave uncached so a rerun retries it
                    f.write(json.dumps({"pid": k, "entities": ex.entities, "relations": ex.relations}) + "\n")
                f.flush()
                n += len(b)
                if n % 100 < a.batch:
                    el = time.time() - t0
                    print(f"{n}/{len(todo)} passages, {n / el:.2f}/s, empty {empty}, eta {(len(todo) - n) / (n / el) / 60:.0f} min", flush=True)
    print("done", n, "empty", empty, flush=True)


if __name__ == "__main__":
    main()
