import json
import random
import re
import statistics
from collections import defaultdict

from retrieval import data
from retrieval.genres import OUT as GENRES

QUESTION = "Will the agent answer the new question correctly after seeing this past example?"


def split(questions, fold, size):
    rng = random.Random(0)
    val, train = set(), set()
    for user in range(1, 11):
        ids = [q["id"] for q in questions if q["split"] == "train" and q["id"].startswith(f"steam_sample_{user}/")]
        rng.shuffle(ids)
        val.update(ids[5 * fold:5 * fold + 5])
        train.update([i for i in ids if i not in val][:size])
    return val, train


def genres(prompt, table):
    first, second = (", ".join(table[g]["genres"]) if table[g] and table[g]["genres"] else "unknown" for g in re.findall(r'"([^"]+)"', prompt.split("Respond only")[0]))
    return f"first game {first}; second game {second}"


def text(question, example, rank, size, distance, table):
    return (
        f"Similarity rank: {rank} of {size} (distance {distance:.0f})\n"
        f"New question genres: {genres(question, table)}\n"
        f"Past question genres: {genres(example['prompt'], table)}\n\n"
        f"New question: {question}\n\n"
        f"Past question: {example['prompt']}\n"
        f"Agent response: {example['response']}\n"
        f"Reflection: {example['reflection']}"
    )


def load(fold, size=20):
    questions, memory = data.load_steam()
    by_id = {q["id"]: q for q in questions}
    val, train = split(questions, fold, size)
    ranks = json.loads(data.RANKS.read_text(encoding="utf-8"))
    table = json.loads(GENRES.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in data.RESPONSES.read_text(encoding="utf-8").splitlines()]
    answers = {(r["question"], r["entry"]): r for r in records if r["entry"] and r["repeat"] == 0}
    alone = defaultdict(list)
    for r in records:
        if r["entry"] is None:
            alone[r["question"]].append(r)
    rows = {"train": [], "val": []}
    for q in questions:
        side = "val" if q["id"] in val else "train" if q["id"] in train else None
        if side is None:
            continue
        for rank, (entry, distance) in enumerate(ranks[q["id"]], 1):
            if side == "train" and entry in val:
                continue
            a = answers[(q["id"], entry)]
            rows[side].append({
                "question": q["id"],
                "entry": entry,
                "rank": rank,
                "distance": distance,
                "p": a["p_correct"],
                "correct": a["pred"] == a["y_true"],
            })
    for side in ("train", "val"):
        for r in rows[side]:
            q = by_id[r["question"]]
            r["text"] = text(q["prompt"], memory[r["entry"]], r["rank"], len(q["pool"]), r["distance"], table)
    no_memory = {
        q: (statistics.fmean(r["pred"] == r["y_true"] for r in rs), statistics.fmean(r["p_correct"] for r in rs))
        for q, rs in alone.items()
    }
    return rows, no_memory
