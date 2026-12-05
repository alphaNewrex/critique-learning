import json
import random
import statistics
from collections import defaultdict

from retrieval import data

QUESTION = "Will the agent answer the new question correctly after seeing this past example?"


def val_ids(questions, fold):
    rng = random.Random(0)
    val = set()
    for user in range(1, 11):
        ids = [q["id"] for q in questions if q["split"] == "train" and q["id"].startswith(f"steam_sample_{user}/")]
        rng.shuffle(ids)
        val.update(ids[5 * fold:5 * fold + 5])
    return val


def text(question, example, rank, size, distance):
    return (
        f"Similarity rank: {rank} of {size} (distance {distance:.0f})\n\n"
        f"New question: {question}\n\n"
        f"Past question: {example['prompt']}\n"
        f"Agent response: {example['response']}\n"
        f"Reflection: {example['reflection']}"
    )


def load(fold):
    questions, memory = data.load_steam()
    val = val_ids(questions, fold)
    ranks = json.loads(data.RANKS.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in data.RESPONSES.read_text(encoding="utf-8").splitlines()]
    answers = {(r["question"], r["entry"]): r for r in records if r["entry"] and r["repeat"] == 0}
    alone = defaultdict(list)
    for r in records:
        if r["entry"] is None:
            alone[r["question"]].append(r)
    rows = {"train": [], "val": []}
    for q in questions:
        if q["split"] != "train":
            continue
        side = "val" if q["id"] in val else "train"
        for rank, (entry, distance) in enumerate(ranks[q["id"]], 1):
            if side == "train" and entry in val:
                continue
            a = answers[(q["id"], entry)]
            rows[side].append({
                "question": q["id"],
                "entry": entry,
                "rank": rank,
                "text": text(q["prompt"], memory[entry], rank, len(q["pool"]), distance),
                "p": a["p_correct"],
                "correct": a["pred"] == a["y_true"],
            })
    no_memory = {
        q: (statistics.fmean(r["pred"] == r["y_true"] for r in rs), statistics.fmean(r["p_correct"] for r in rs))
        for q, rs in alone.items()
    }
    return rows, no_memory
