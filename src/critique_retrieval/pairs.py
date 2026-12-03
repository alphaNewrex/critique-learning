"""Turns logged responses into labeled pairs, room estimates and training files."""

import hashlib
import statistics
from collections import defaultdict

from critique_retrieval.config import SEED, SPLIT_FRACTIONS
from critique_retrieval.prompts import SCORING_QUESTION, pair_text


def assign_splits(question_ids: list[str]) -> dict[str, str]:
    """Splits whole questions, so no question's pairs land on both sides."""
    def order(question_id: str) -> str:
        return hashlib.sha256(f"{SEED}\0{question_id}".encode("utf-8")).hexdigest()

    ranked = sorted(question_ids, key=order)
    splits, start = {}, 0
    names = list(SPLIT_FRACTIONS)
    for name in names:
        end = start + round(len(ranked) * SPLIT_FRACTIONS[name])
        if name == names[-1]:
            end = len(ranked)
        splits.update({question_id: name for question_id in ranked[start:end]})
        start = end
    return splits


def correct_probability(record: dict) -> float | None:
    if not record["probabilities"]:
        return None
    return record["probabilities"][record["y_true"]]


def build_pairs(records: list[dict]) -> list[dict]:
    """Compares each example with the question's mean no-memory probability."""
    baselines = defaultdict(list)
    for r in records:
        p = correct_probability(r)
        if r["entry_id"] is None and p is not None:
            baselines[r["question_id"]].append(p)
    pairs = []
    for r in records:
        p = correct_probability(r)
        if r["entry_id"] is None or r["repeat"] != 0 or p is None:
            continue
        if r["question_id"] not in baselines:
            continue
        baseline = statistics.fmean(baselines[r["question_id"]])
        pairs.append(
            {
                "question_id": r["question_id"],
                "entry_id": r["entry_id"],
                "task": r["task"],
                "p_with_example": p,
                "p_no_memory": baseline,
                "delta": p - baseline,
                "correct_with_example": r["correct"],
            }
        )
    return pairs


def noise_margin(records: list[dict], quantile: float = 0.95) -> float:
    """The change in probability seen between identical repeated calls."""
    groups = defaultdict(list)
    for r in records:
        p = correct_probability(r)
        if p is not None:
            groups[(r["question_id"], r["entry_id"])].append(p)
    gaps = sorted(max(v) - min(v) for v in groups.values() if len(v) > 1)
    if not gaps:
        raise ValueError("no repeated calls to measure noise from")
    return gaps[min(int(len(gaps) * quantile), len(gaps) - 1)]


def room_report(records: list[dict], shortlists: list[dict]) -> dict:
    """Answer accuracy on train questions for each way of picking one example.

    The best-of-ten figure is an upper bound and is inflated by answer noise.
    """
    answers = {(r["question_id"], r["entry_id"]): r for r in records if r["repeat"] == 0}
    totals = defaultdict(lambda: defaultdict(float))
    for shortlist in shortlists:
        qid = shortlist["question_id"]
        baseline = answers.get((qid, None))
        results = [answers.get((qid, c["entry_id"])) for c in shortlist["candidates"]]
        if baseline is None or any(r is None for r in results):
            continue
        scores = [float(r["correct"]) for r in results]
        task = totals[baseline["task"]]
        task["questions"] += 1
        task["no_memory"] += baseline["correct"]
        task["nearest"] += scores[0]
        task["random"] += statistics.fmean(scores)
        task["best_of_list"] += max(scores)
        task["example_changes_outcome"] += min(scores) != max(scores)
    report = {}
    for name, task in totals.items():
        n = task.pop("questions")
        report[name] = {"questions": int(n), **{k: round(v / n, 3) for k, v in task.items()}}
    return report


def laya_row(pair: dict, questions: dict, entries: dict, helpful: bool) -> dict:
    text = pair_text(questions[pair["question_id"]]["prompt"], entries[pair["entry_id"]])
    return {
        "state": text,
        "questions": {"helpful": {"type": "noul", "instructions": SCORING_QUESTION}},
        "expected": {"helpful": helpful},
    }


def export_rows(pairs: list[dict], margin: float, questions: dict, entries: dict) -> dict:
    """Builds Laya rows per split, dropping pairs whose change is within the noise."""
    splits = assign_splits(sorted({p["question_id"] for p in pairs}))
    rows = defaultdict(list)
    dropped = 0
    for pair in pairs:
        if abs(pair["delta"]) <= margin:
            dropped += 1
            continue
        row = laya_row(pair, questions, entries, pair["delta"] > margin)
        rows[splits[pair["question_id"]]].append(row)
    return {"rows": dict(rows), "dropped": dropped}


def export_reasoned_rows(consensus: dict, questions: dict, entries: dict, splits: dict | None = None) -> dict:
    """Builds Laya rows with the models' consensus as the target probability."""
    splits = splits or assign_splits(sorted(consensus))
    rows = defaultdict(list)
    for question_id, scores in consensus.items():
        for entry_id, score in scores.items():
            text = pair_text(questions[question_id]["prompt"], entries[entry_id])
            rows[splits[question_id]].append(
                {
                    "state": text,
                    "questions": {"helpful": {"type": "noul", "instructions": SCORING_QUESTION}},
                    "gold": {"helpful": {"probabilities": {"false": 1 - score, "true": score}}},
                    "question_id": question_id,
                    "entry_id": entry_id,
                }
            )
    return dict(rows)
