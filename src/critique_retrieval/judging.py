"""Collects reasoned usefulness scores from Devin CLI.

These are one model's opinion of each example, unlike the measured labels in
labeling.py. They feed a comparison method and never replace those labels.
"""

import json
import random
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
from tqdm import tqdm

from critique_retrieval.config import ROOT, SEED
from critique_retrieval.io import read_jsonl

PROFILE = ROOT / ".devin" / "agents" / "reasoning-labeler.md"
TIMEOUT_SECONDS = 300


def profile_instructions(path: Path = PROFILE) -> str:
    return path.read_text(encoding="utf-8").split("---", 2)[2].strip()


def build_tasks(questions: list[dict], shortlists: list[dict], memory: list[dict]) -> list[dict]:
    """Builds one task per train question, in an order that hides similarity rank."""
    entries = {e["entry_id"]: e for e in memory}
    by_question = {q["question_id"]: q for q in questions}
    tasks = []
    for shortlist in shortlists:
        question = by_question[shortlist["question_id"]]
        if question["split"] != "train":
            continue
        ids = [c["entry_id"] for c in shortlist["candidates"]]
        random.Random(f"{SEED}\0{question['question_id']}").shuffle(ids)
        tasks.append(
            {
                "question_id": question["question_id"],
                "task": question["task"],
                "question": question["prompt"],
                "entry_ids": ids,
                "candidates": [
                    {
                        "candidate": number,
                        "past_question": entries[entry_id]["prompt"],
                        "agent_response": entries[entry_id]["response"],
                        "reflection": entries[entry_id]["reflection"],
                    }
                    for number, entry_id in enumerate(ids, start=1)
                ],
            }
        )
    return tasks


def build_prompt(instructions: str, task: dict) -> str:
    payload = {"new_question": task["question"], "candidates": task["candidates"]}
    return f"{instructions}\n\nInput:\n{json.dumps(payload, ensure_ascii=False, indent=1)}"


def parse_judgment(output: str, entry_ids: list[str]) -> list[dict]:
    """Reads the final JSON object and maps candidates back to memory entries."""
    start = output.find('{"rankings"')
    if start == -1:
        start = output.find("{")
    if start == -1:
        raise ValueError("no JSON in output")
    data, _ = json.JSONDecoder().raw_decode(output[start:])
    rankings = data["rankings"]
    numbers = sorted(r["candidate"] for r in rankings)
    if numbers != list(range(1, len(entry_ids) + 1)):
        raise ValueError(f"expected each candidate once, got {numbers}")
    if not all(0 <= r["score"] <= 1 for r in rankings):
        raise ValueError("score outside 0 to 1")
    return [
        {
            "entry_id": entry_ids[r["candidate"] - 1],
            "score": float(r["score"]),
            "reason": r.get("reason", ""),
        }
        for r in rankings
    ]


def devin_runner(prompt: str, model: str) -> str:
    # An empty folder keeps this repo's answer files out of the agent's reach.
    with tempfile.TemporaryDirectory() as folder:
        prompt_file = Path(folder) / "prompt.md"
        prompt_file.write_text(prompt, encoding="utf-8")
        result = subprocess.run(
            [
                "devin", "--print", "--prompt-file", str(prompt_file), "--model", model,
                "--permission-mode", "auto", "--respect-workspace-trust", "false",
            ],
            cwd=folder, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-300:] or f"exit {result.returncode}")
    return result.stdout


def judge(task: dict, instructions: str, model: str, runner) -> dict:
    output = runner(build_prompt(instructions, task), model)
    return {
        "question_id": task["question_id"],
        "task": task["task"],
        "model": model,
        "scores": parse_judgment(output, task["entry_ids"]),
    }


def run(tasks: list[dict], model: str, log: Path, workers: int = 4, runner=devin_runner) -> dict:
    existing = read_jsonl(log) if log.exists() else []
    done = {r["question_id"] for r in existing if r["model"] == model}
    todo = [t for t in tasks if t["question_id"] not in done]
    instructions = profile_instructions()
    failures = 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(judge, t, instructions, model, runner): t for t in todo}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"judging {model}"):
            try:
                record = future.result()
            except Exception as error:
                failures += 1
                tqdm.write(f"{futures[future]['question_id']}: {error}")
                continue
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    return {"skipped": len(done), "ran": len(todo) - failures, "failed": failures}


def _ranks(values: list[float]) -> np.ndarray:
    """Ranks with ties averaged, for Spearman correlation."""
    data = np.array(values)
    order = np.argsort(data, kind="stable")
    ranks = np.empty(len(data))
    ranks[order] = np.arange(len(data), dtype=float)
    for value in np.unique(data):
        tied = data == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    x, y = _ranks(a), _ranks(b)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _top(scores: dict[str, float]) -> str:
    return max(sorted(scores), key=lambda entry_id: scores[entry_id])


def compare(records: list[dict], shortlists: list[dict], models: list[str]) -> dict:
    """Compares models on the questions all of them scored, per task and overall.

    Top-pick chance is 0.10 for agreement and for matching the nearest example.
    """
    scores = defaultdict(dict)
    tasks = {}
    for r in records:
        if r["model"] in models:
            scores[r["question_id"]][r["model"]] = {s["entry_id"]: s["score"] for s in r["scores"]}
            tasks[r["question_id"]] = r["task"]
    nearest = {s["question_id"]: s["candidates"][0]["entry_id"] for s in shortlists}
    complete = [q for q, by_model in scores.items() if len(by_model) == len(models)]
    if not complete:
        return {}
    report = {}
    for task in [*sorted({tasks[q] for q in complete}), "all"]:
        chosen = [q for q in complete if task in ("all", tasks[q])]
        row = {"questions": len(chosen), "models": {}, "pairs": {}}
        for model in models:
            tops = [_top(scores[q][model]) for q in chosen]
            values = [v for q in chosen for v in scores[q][model].values()]
            row["models"][model] = {
                "picks_nearest": round(np.mean([t == nearest[q] for t, q in zip(tops, chosen)]), 3),
                "mean_score": round(float(np.mean(values)), 3),
                "mean_top_score": round(float(np.mean([max(scores[q][model].values()) for q in chosen])), 3),
            }
        for a, b in combinations(models, 2):
            rhos = []
            for q in chosen:
                ids = sorted(scores[q][a])
                rho = _spearman([scores[q][a][i] for i in ids], [scores[q][b][i] for i in ids])
                if rho is not None:
                    rhos.append(rho)
            row["pairs"][f"{a} vs {b}"] = {
                "spearman": round(float(np.mean(rhos)), 3),
                "same_top": round(np.mean([_top(scores[q][a]) == _top(scores[q][b]) for q in chosen]), 3),
            }
        row["all_same_top"] = round(
            np.mean([len({_top(scores[q][m]) for m in models}) == 1 for q in chosen]), 3
        )
        report[task] = row
    return report


def consensus(records: list[dict], models: list[str], exclude=None) -> dict[str, dict[str, float]]:
    """Averages each entry's rank position across models, from 0 (worst) to 1 (best).

    Ranks are used because the models' raw scores sit on different scales. Entries
    where `exclude(question_id, entry_id)` is true are dropped before ranking, and
    questions left with fewer than two entries are skipped.
    """
    scores = defaultdict(dict)
    for r in records:
        if r["model"] in models:
            scores[r["question_id"]][r["model"]] = {s["entry_id"]: s["score"] for s in r["scores"]}
    result = {}
    for question_id, by_model in scores.items():
        if len(by_model) != len(models):
            continue
        ids = sorted(next(iter(by_model.values())))
        if exclude:
            ids = [i for i in ids if not exclude(question_id, i)]
        if len(ids) < 2:
            continue
        ranks = [_ranks([by_model[m][i] for i in ids]) / (len(ids) - 1) for m in models]
        result[question_id] = dict(zip(ids, np.mean(ranks, axis=0).tolist()))
    return result
