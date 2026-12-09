import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import comb

from tqdm import tqdm

from retrieval import data, pairs
from retrieval.build import label

OUT = data.ROOT / "logs/retrieval/steam_test_responses.jsonl"
MODELS = data.ROOT / "logs/retrieval/models"
EPOCH = "3"


def picks():
    rows, _ = pairs.load("test")
    by_question = defaultdict(list)
    for r in rows["val"]:
        by_question[r["question"]].append(r)
    chosen = {
        "no memory": {q: None for q in by_question},
        "stella top-1": {q: min(c, key=lambda r: r["rank"])["entry"] for q, c in by_question.items()},
    }
    for kind in ("laya", "bert"):
        scores = json.loads((MODELS / f"{kind}_flip_n20_foldtest.json").read_text(encoding="utf-8"))[EPOCH]
        best = {}
        for r, s in zip(rows["val"], scores):
            if r["question"] not in best or (s, -r["rank"]) > best[r["question"]][0]:
                best[r["question"]] = ((s, -r["rank"]), r["entry"])
        chosen[kind] = {q: e for q, (_, e) in best.items()}
    return chosen


def sign_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2 ** n)


def main():
    questions, memory = data.load_steam()
    by_id = {q["id"]: q for q in questions}
    chosen = picks()
    done = {(r["question"], r["entry"]): r for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())} if OUT.exists() else {}
    todo = sorted({(q, e) for c in chosen.values() for q, e in c.items()} - done.keys(), key=str)
    with open(OUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(8) as pool:
        for record in tqdm(pool.map(lambda c: label.ask((by_id[c[0]], c[1], 0), memory), todo), total=len(todo)):
            done[(record["question"], record["entry"])] = record
            f.write(json.dumps(record) + "\n")
            f.flush()
    right = {name: {q: done[(q, e)]["pred"] == done[(q, e)]["y_true"] for q, e in c.items()} for name, c in chosen.items()}
    stella = right["stella top-1"]
    for name, r in right.items():
        a = sum(r[q] and not stella[q] for q in r)
        b = sum(stella[q] and not r[q] for q in r)
        print(f"{name:14} accuracy {statistics.fmean(r.values()):.3f} | only {name} right {a}, only stella right {b}, sign test p={sign_p(a, b):.3f}")


if __name__ == "__main__":
    main()
