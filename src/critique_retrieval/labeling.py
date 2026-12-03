"""Runs the answering model and records the probability of each answer.

Every response is appended to a log as soon as it arrives, so a stopped run
resumes without paying twice. That log cannot be regenerated once the snapshot
in config.MODEL shuts down, so it is committed.
"""

import hashlib
import json
import math
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from critique_retrieval.config import (
    MODEL,
    NOISE_BASELINE_REPEATS,
    NOISE_PAIR_FRACTION,
    PRICE_INPUT,
    PRICE_OUTPUT,
    SEED,
)
from critique_retrieval.io import read_jsonl
from critique_retrieval.prompts import SYSTEM_PROMPT, no_memory_prompt, one_example_prompt

# The answer arrives within the first tokens. The paper's 8192 limit only pays
# for the extra reflection the model sometimes writes after its JSON.
MAX_OUTPUT_TOKENS = 32
TOP_LOGPROBS = 5
_CHOICE = re.compile(r'"?choice"?\s*:\s*"?(\d+)')


def plan_calls(questions: list[dict], shortlists: list[dict], memory: list[dict]) -> list[dict]:
    """Lists every call for the train questions, including repeats for measuring noise."""
    entries = {e["entry_id"]: e for e in memory}
    candidates = {s["question_id"]: s["candidates"] for s in shortlists}
    rng = random.Random(SEED)
    calls = []
    for q in questions:
        if q["split"] != "train":
            continue
        for repeat in range(NOISE_BASELINE_REPEATS):
            calls.append(_call(q, None, no_memory_prompt(q["prompt"]), repeat))
        for candidate in candidates[q["question_id"]]:
            entry = entries[candidate["entry_id"]]
            prompt = one_example_prompt(q["prompt"], entry)
            calls.append(_call(q, entry["entry_id"], prompt, 0))
            if rng.random() < NOISE_PAIR_FRACTION:
                calls.append(_call(q, entry["entry_id"], prompt, 1))
    return calls


def _call(question: dict, entry_id: str | None, prompt: str, repeat: int) -> dict:
    digest = hashlib.sha256(f"{MODEL}\0{prompt}\0{repeat}".encode("utf-8")).hexdigest()
    return {
        "key": digest[:32],
        "question_id": question["question_id"],
        "task": question["task"],
        "entry_id": entry_id,
        "repeat": repeat,
        "prompt": prompt,
        "y_true": question["y_true"],
        "options": question["options"],
    }


def estimate(calls: list[dict]) -> dict:
    # Rough character count: about 3.5 characters per token on this text.
    input_tokens = sum(len(c["prompt"]) + len(SYSTEM_PROMPT) for c in calls) / 3.5
    output_tokens = len(calls) * MAX_OUTPUT_TOKENS * 0.5
    cost = (input_tokens * PRICE_INPUT + output_tokens * PRICE_OUTPUT) / 1e6
    return {"calls": len(calls), "input_tokens": int(input_tokens), "usd": round(cost, 2)}


def parse_choice(tokens: list[dict], options: list[str]) -> dict:
    """Finds the answer token and reads each option's probability from it.

    Each token is {"token": str, "top": {token: logprob}}. Variants that differ
    only in spacing or quotes are added together.
    """
    text = "".join(t["token"] for t in tokens)
    match = _CHOICE.search(text)
    if not match or match.group(1) not in options:
        return {"pred": None, "probabilities": None}
    start, position = match.start(1), 0
    for token in tokens:
        if position <= start < position + len(token["token"]):
            probabilities = {option: 0.0 for option in options}
            for variant, logprob in token["top"].items():
                option = variant.strip(' "')
                if option in probabilities:
                    probabilities[option] += math.exp(logprob)
            return {"pred": match.group(1), "probabilities": probabilities}
        position += len(token["token"])
    return {"pred": None, "probabilities": None}


def ask(client, call: dict) -> dict:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": call["prompt"]},
        ],
        temperature=0,
        max_tokens=MAX_OUTPUT_TOKENS,
        logprobs=True,
        top_logprobs=TOP_LOGPROBS,
    )
    choice = response.choices[0]
    content = choice.logprobs.content if choice.logprobs else []
    tokens = [
        {"token": t.token, "top": {a.token: a.logprob for a in t.top_logprobs}} for t in content
    ]
    parsed = parse_choice(tokens, call["options"])
    usage = response.usage
    return {
        **{k: call[k] for k in ("key", "question_id", "task", "entry_id", "repeat", "y_true")},
        **parsed,
        "correct": parsed["pred"] == call["y_true"],
        "model": response.model,
        "system_fingerprint": response.system_fingerprint,
        "text": choice.message.content,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
    }


def run(client, calls: list[dict], log: Path, workers: int = 8) -> dict:
    done = {r["key"] for r in read_jsonl(log)} if log.exists() else set()
    todo = list({c["key"]: c for c in calls if c["key"] not in done}.values())
    lock = threading.Lock()
    failures = 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(ask, client, call) for call in todo]
        for future in tqdm(as_completed(futures), total=len(futures), desc="labeling"):
            try:
                record = future.result()
            except Exception as error:
                failures += 1
                tqdm.write(f"call failed: {error}")
                continue
            with lock:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
    return {"skipped": len(done), "ran": len(todo) - failures, "failed": failures}
