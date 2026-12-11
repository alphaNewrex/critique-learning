"""Answers questions with ANSWER_MODEL on Azure, which returns no probabilities."""

import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from critique_retrieval import shuffle
from critique_retrieval.config import ROOT, SEED
from critique_retrieval.io import read_jsonl
from critique_retrieval.labeling import _CHOICE
from critique_retrieval.prompts import SYSTEM_PROMPT, examples_prompt, no_memory_prompt, one_example_prompt

MAX_OUTPUT_TOKENS = 4000


def azure_client():
    from openai import OpenAI

    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)", line)
        if match:
            env[match[1]] = match[2].strip().strip("\"'")
    key = env["AZURE_API_KEY"]
    resource = re.sub(r"/api/projects/.*", "", env["AZURE_BASE_URL"].rstrip("/"))
    return OpenAI(
        api_key=key, base_url=f"{resource}/openai/v1", default_headers={"api-key": key},
        max_retries=5, timeout=120,
    )


def _call(model: str, condition: str, question: dict, entry_id, prompt: str) -> dict:
    return {
        "model": model,
        "condition": condition,
        "question_id": question["question_id"],
        "task": question["task"],
        "entry_id": entry_id,
        "prompt": prompt,
        "y_true": question["y_true"],
        "options": question["options"],
    }


def plan_room_check(questions, shortlists, memory, picks, tasks, model) -> list[dict]:
    """Plans train-only calls: no memory, the nearest example, and the consensus pick."""
    entries = {e["entry_id"]: e for e in memory}
    nearest = {s["question_id"]: s["candidates"][0]["entry_id"] for s in shortlists}
    calls = []
    for q in questions:
        if q["split"] != "train" or q["task"] not in tasks:
            continue
        qid = q["question_id"]
        calls.append(_call(model, "no_memory", q, None, no_memory_prompt(q["prompt"])))
        calls.append(
            _call(model, "nearest", q, nearest[qid], one_example_prompt(q["prompt"], entries[nearest[qid]]))
        )
        if qid in picks:
            top = max(sorted(picks[qid]), key=lambda entry_id: picks[qid][entry_id])
            calls.append(_call(model, "consensus", q, top, one_example_prompt(q["prompt"], entries[top])))
    return calls


def plan_test(questions, shortlists, memory, tasks, model, picks=None) -> list[dict]:
    """Plans test questions: no memory, nearest, a random short-list pick, the paper's top 5,
    and each model's top pick. `picks` maps a condition name to entry scores per question."""
    picks = picks or {}
    entries = {e["entry_id"]: e for e in memory}
    candidates = {s["question_id"]: [c["entry_id"] for c in s["candidates"]] for s in shortlists}
    calls = []
    for q in questions:
        if q["split"] != "test" or q["task"] not in tasks:
            continue
        ids = candidates[q["question_id"]]
        # Seeded per question, so a rerun or a subset picks the same example.
        pick = random.Random(f"{SEED}:{q['question_id']}").choice(ids)
        calls.append(_call(model, "no_memory", q, None, no_memory_prompt(q["prompt"])))
        calls.append(_call(model, "nearest", q, ids[0], one_example_prompt(q["prompt"], entries[ids[0]])))
        calls.append(_call(model, "random", q, pick, one_example_prompt(q["prompt"], entries[pick])))
        for k in (3, 5):
            calls.append(
                _call(model, f"top{k}", q, ids[:k], examples_prompt(q["prompt"], [entries[i] for i in ids[:k]]))
            )
        for condition, by_question in picks.items():
            if q["question_id"] in by_question:
                scores = by_question[q["question_id"]]
                ranked = sorted(sorted(scores), key=lambda entry_id: -scores[entry_id])
                calls.append(_call(model, condition, q, ranked[0], one_example_prompt(q["prompt"], entries[ranked[0]])))
                calls.append(
                    _call(model, f"{condition}@3", q, ranked[:3],
                          examples_prompt(q["prompt"], [entries[i] for i in ranked[:3]]))
                )
    return calls


NO_MEMORY = "none"


def plan_outcomes(questions, shortlists, memory, tasks, model, samples, exclude=None) -> list[dict]:
    """Plans train calls that measure each candidate's effect: every short-list entry, and no
    memory, asked `samples` times. `exclude(question_id, entry_id)` drops entries test never offers."""
    entries = {e["entry_id"]: e for e in memory}
    candidates = {s["question_id"]: [c["entry_id"] for c in s["candidates"]] for s in shortlists}
    calls = []
    for q in questions:
        if q["split"] != "train" or q["task"] not in tasks:
            continue
        ids = [e for e in candidates[q["question_id"]] if e in entries and not (exclude and exclude(q["question_id"], e))]
        for entry_id in [NO_MEMORY, *ids]:
            prompt = (no_memory_prompt(q["prompt"]) if entry_id == NO_MEMORY
                      else one_example_prompt(q["prompt"], entries[entry_id]))
            for i in range(samples):
                calls.append(_call(model, f"outcome|{entry_id}|{i}", q, entry_id, prompt))
    return calls


def outcome_rates(records: list[dict]) -> dict[str, dict[str, float]]:
    """The share of correct answers per question and candidate, NO_MEMORY included."""
    hits = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["condition"].startswith("outcome|"):
            hits[r["question_id"]][r["entry_id"]].append(r["correct"])
    return {q: {e: sum(v) / len(v) for e, v in by_entry.items()} for q, by_entry in hits.items()}


def plan_robust(questions, shortlists, memory, tasks, model, examples, kinds=("shuffle", "repeat")) -> list[dict]:
    """Plans the extra variants for shuffling and voting; variant 0 is the condition's existing run.

    `examples` maps a condition name to the entry ids it shows per question. `kinds` picks
    shuffled variants, unchanged repeats, or both.
    """
    entries = {e["entry_id"]: e for e in memory}
    calls = []
    for q in questions:
        if q["split"] != "test" or q["task"] not in tasks:
            continue
        for condition, by_question in examples.items():
            ids = by_question[q["question_id"]]
            for i, order in enumerate(shuffle.orders(q)[1:], 1):
                for name, variant in ((f"{condition}~shuffle{i}", shuffle.relabel(q, order)),
                                      (f"{condition}~repeat{i}", {**q, "order": q["options"]})):
                    if name.rpartition("~")[2].rstrip("0123456789") not in kinds:
                        continue
                    prompt = (examples_prompt(variant["prompt"], [entries[e] for e in ids]) if ids
                              else no_memory_prompt(variant["prompt"]))
                    call = _call(model, name, variant, ids[0] if len(ids) == 1 else ids or None, prompt)
                    calls.append({**call, "order": variant.get("order", order)})
    return calls


def ask(client, call: dict) -> dict:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=call["model"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": call["prompt"]},
        ],
        max_completion_tokens=MAX_OUTPUT_TOKENS,
    )
    latency = time.perf_counter() - start
    text = response.choices[0].message.content or ""
    match = _CHOICE.search(text)
    pred = match.group(1) if match and match.group(1) in call["options"] else None
    keep = ("model", "condition", "question_id", "task", "entry_id", "y_true", "order")
    return {
        **{k: call[k] for k in keep if k in call},
        "pred": pred,
        "correct": pred == call["y_true"],
        "text": text,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "latency_s": round(latency, 3),
    }


def run(client, calls: list[dict], log: Path, workers: int = 16) -> dict:
    identity = lambda r: (r["model"], r["condition"], r["question_id"])
    done = {identity(r) for r in read_jsonl(log)} if log.exists() else set()
    todo = [c for c in calls if identity(c) not in done]
    failures = 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(ask, client, call) for call in todo]
        for future in tqdm(as_completed(futures), total=len(futures), desc="answering"):
            try:
                record = future.result()
            except Exception as error:
                failures += 1
                tqdm.write(f"call failed: {type(error).__name__}")
                continue
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    return {"skipped": len(done), "ran": len(todo) - failures, "failed": failures}


def _median(values: list[float]) -> float | None:
    values = sorted(values)
    return values[len(values) // 2] if values else None


def summarize(records: list[dict]) -> dict:
    """Reports accuracy per condition, and fixes and breaks against no memory."""
    by_key = defaultdict(dict)
    for r in records:
        by_key[(r["model"], r["task"], r["condition"])][r["question_id"]] = r
    report = {}
    for (model, task, condition), rows in sorted(by_key.items()):
        base = by_key.get((model, task, "no_memory"), {})
        shared = [q for q in rows if q in base]
        report[f"{model}/{task}/{condition}"] = {
            "questions": len(rows),
            "accuracy": round(sum(r["correct"] for r in rows.values()) / len(rows), 3),
            "unparsed": sum(r["pred"] is None for r in rows.values()),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows.values()) / len(rows)),
            "median_latency_s": _median([r["latency_s"] for r in rows.values() if "latency_s" in r]),
            "fixes": sum(rows[q]["correct"] and not base[q]["correct"] for q in shared),
            "breaks": sum(base[q]["correct"] and not rows[q]["correct"] for q in shared),
        }
    return report
