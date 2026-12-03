"""Load HippoRAG 2's benchmark splits (MuSiQue, 2WikiMultihopQA, HotpotQA).

Passage text is "title\ntext", as in HippoRAG 2. Gold passages are the supporting ones.
"""
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"


def pid(title: str, text: str) -> str:
    return hashlib.md5(f"{title}\n{text}".encode()).hexdigest()[:16]


def load(name: str, n_questions: int | None = None):
    qs = json.loads((DATA / f"{name}.json").read_text())
    corpus = json.loads((DATA / f"{name}_corpus.json").read_text())
    passages = {}
    for c in corpus:
        passages[pid(c["title"], c["text"])] = {"title": c["title"], "text": c["text"]}
    questions = []
    for q in qs[:n_questions] if n_questions else qs:
        if name == "musique":
            gold = [pid(p["title"], p["paragraph_text"]) for p in q["paragraphs"] if p["is_supporting"]]
            answers = [q["answer"]] + q.get("answer_aliases", [])
            question = q["question"]
        else:
            titles = {t for t, _ in q["supporting_facts"]}
            gold = [pid(t, " ".join(s)) for t, s in q["context"] if t in titles]
            # corpus text joins sentences without the leading spaces some splits keep
            gold = [g if g in passages else None for g in gold]
            if None in gold:
                ctx = {t: s for t, s in q["context"]}
                gold = []
                for t in titles:
                    cands = [k for k, v in passages.items() if v["title"] == t]
                    want = "".join(ctx[t]).replace(" ", "")
                    best = [k for k in cands if passages[k]["text"].replace(" ", "") == want] or cands[:1]
                    gold.extend(best)
            answers = [q["answer"]]
            question = q["question"]
        questions.append({"id": q.get("id") or q.get("_id"), "question": question,
                          "answers": answers, "gold": gold})
    return questions, passages


if __name__ == "__main__":
    for n in ["musique", "2wikimultihopqa", "hotpotqa"]:
        qs, ps = load(n)
        missing = sum(1 for q in qs for g in q["gold"] if g not in ps)
        print(n, len(qs), "questions", len(ps), "passages", "gold/q", sum(len(q["gold"]) for q in qs) / len(qs), "missing gold", missing)
