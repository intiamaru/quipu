"""Turn bench/cache/results_*.json + published.json into bench/RESULTS.md tables."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
DS = ["musique", "2wikimultihopqa", "hotpotqa"]
NAMES = {"musique": "MuSiQue", "2wikimultihopqa": "2Wiki", "hotpotqa": "HotpotQA"}
LABEL = {
    "bm25": "BM25 (quipu SQL)", "dense": "Dense", "hybrid": "Hybrid (BM25 + dense, RRF)",
    "hipporag2": "HippoRAG 2 design (no LLM filter)", "hipporag2_llm": "HippoRAG 2 design + LLM fact filter",
    "graph": "**quipu graph** (default)", "graph_fuse": "quipu graph + RRF fusion",
    "graph_llm": "**quipu graph + LLM fact filter**", "dense_rerank": "Dense + cross-encoder rerank",
    "graph_rerank": "quipu graph + cross-encoder rerank",
}


def load(tag):
    out = {}
    for d in DS:
        p = HERE / "cache" / f"results_{d}_{tag}.json"
        if p.exists():
            out[d] = json.loads(p.read_text())
    return out


def table(res, metric, configs):
    rows = [f"| Config | " + " | ".join(NAMES[d] for d in DS) + " | Avg |",
            "|---|" + "---:|" * (len(DS) + 1)]
    for c in configs:
        vals = [res.get(d, {}).get(c, {}).get(metric) for d in DS]
        have = [v for v in vals if v is not None]
        if not have:
            continue
        avg = f"{sum(have) / len(have):.1f}" if len(have) == len(DS) else "–"
        rows.append(f"| {LABEL.get(c, c)} | " + " | ".join("–" if v is None else f"{v:.1f}" for v in vals) + f" | {avg} |")
    return "\n".join(rows)


def main(tag="bge_base_en_v1_5"):
    res = load(tag)
    pub = json.loads((HERE / "published.json").read_text())
    configs = list(LABEL) + sorted({c for r in res.values() for c in r} - set(LABEL))
    lines = ["## Recall@5 (quipu runs, bge-base-en-v1.5 embeddings, Haiku extraction)", "",
             table(res, "recall@5", configs), "",
             "## Recall@2", "", table(res, "recall@2", configs), ""]
    if any("f1" in v for r in res.values() for v in r.values()):
        lines += ["## QA F1 (reader: Claude Haiku, top-5 passages)", "", table(res, "f1", configs), ""]
    lines += ["## Latency per query (p50 / p95 ms, Postgres 17 in Docker on an M5 laptop)", "",
              "| Config | " + " | ".join(NAMES[d] for d in DS) + " |", "|---|" + "---:|" * len(DS)]
    for c in configs:
        cells = [res.get(d, {}).get(c) for d in DS]
        if any(cells):
            lines.append(f"| {LABEL.get(c, c)} | " + " | ".join(
                f"{x['p50_ms']} / {x['p95_ms']}" if x else "–" for x in cells) + " |")
    lines += ["", "## Published (HippoRAG 2 paper, NV-Embed-v2 7B retriever, Llama-3.3-70B)", "",
              "| System | R@5 MuSiQue | 2Wiki | HotpotQA | F1 MuSiQue | 2Wiki | HotpotQA |", "|---|" + "---:|" * 6]
    for s in pub["recall@5"]:
        r, f = pub["recall@5"].get(s), pub["f1"].get(s)
        lines.append(f"| {s} | " + " | ".join(f"{x:.1f}" for x in r) + " | " + " | ".join(f"{x:.1f}" for x in f) + " |")
    for s in pub["f1"]:
        if s not in pub["recall@5"]:
            lines.append(f"| {s} | – | – | – | " + " | ".join(f"{x:.1f}" for x in pub["f1"][s]) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
