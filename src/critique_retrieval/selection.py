"""Scores each short list with the fine-tuned Laya model, and checks its picks."""

from statistics import mean

from critique_retrieval.prompts import SCORING_QUESTION, pair_text

QUESTION = {"helpful": {"type": "noul", "instructions": SCORING_QUESTION}}


class SystemOne:
    """Gives a model that answers one state per `system_one` call Laya's `predict_batch`."""

    def __init__(self, model):
        self.model = model

    def predict_batch(self, states: list[str], questions: dict, batch_size=None) -> list[dict]:
        return [self.model.system_one(state=state, questions=questions) for state in states]


def score(agent, questions: list[dict], shortlists: list[dict], memory: list[dict], keep) -> list[dict]:
    """Laya's probability that each candidate helps, for the questions `keep` accepts."""
    entries = {e["entry_id"]: e for e in memory}
    by_question = {q["question_id"]: q for q in questions}
    rows = []
    for shortlist in shortlists:
        question = by_question[shortlist["question_id"]]
        if not keep(question):
            continue
        ids = [c["entry_id"] for c in shortlist["candidates"]]
        states = [pair_text(question["prompt"], entries[i]) for i in ids]
        results = agent.predict_batch(states, QUESTION, batch_size=len(states))
        rows.append(
            {
                "question_id": question["question_id"],
                "task": question["task"],
                "scores": {i: r["answers"]["helpful"]["noul"] for i, r in zip(ids, results)},
            }
        )
    return rows


def top(scores: dict[str, float]) -> str:
    return max(sorted(scores), key=lambda entry_id: scores[entry_id])


def pick_report(rows: list[dict], consensus: dict, shortlists: list[dict], exclude=None) -> dict:
    """How Laya's pick compares with the nearest example, judged by the consensus scores.

    Entries where `exclude(question_id, entry_id)` is true are removed from both
    Laya's choices and the nearest pick, so the comparison matches test conditions.
    A random pick averages 0.5 consensus score and matches the consensus top about
    one time in the short list's length.
    """
    keep = lambda q, e: not (exclude and exclude(q, e))
    nearest = {
        s["question_id"]: next(c["entry_id"] for c in s["candidates"] if keep(s["question_id"], c["entry_id"]))
        for s in shortlists
        if any(keep(s["question_id"], c["entry_id"]) for c in s["candidates"])
    }
    picks = {
        r["question_id"]: top({e: p for e, p in r["scores"].items() if keep(r["question_id"], e)})
        for r in rows
        if r["question_id"] in consensus
    }
    report = {}
    for task in [*sorted({r["task"] for r in rows}), "all"]:
        chosen = [r["question_id"] for r in rows if task in ("all", r["task"]) and r["question_id"] in picks]
        if not chosen:
            continue
        best = {q: top(consensus[q]) for q in chosen}
        report[task] = {
            "questions": len(chosen),
            "laya_matches_top": round(mean(picks[q] == best[q] for q in chosen), 3),
            "nearest_matches_top": round(mean(nearest[q] == best[q] for q in chosen), 3),
            "laya_pick_score": round(mean(consensus[q][picks[q]] for q in chosen), 3),
            "nearest_pick_score": round(mean(consensus[q][nearest[q]] for q in chosen), 3),
        }
    return report
