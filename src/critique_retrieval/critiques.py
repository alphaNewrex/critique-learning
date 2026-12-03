"""Rewrites the stored critiques with a stronger critic through Devin CLI.

Each memory entry keeps its train question. The agent response becomes
ANSWER_MODEL's own no-memory answer, and the critic writes the paper's
reflection after it is told the correct answer, as in the paper's pipeline.
Retrieval reads only the question, so short lists do not change.
"""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from critique_retrieval.io import read_jsonl
from critique_retrieval.judging import devin_runner
from critique_retrieval.prompts import SYSTEM_PROMPT

# The paper's reflection request (pipeline/prompt_library.py), word for word.
_FORMAT = (
    "{'correct_answer': '<correct_answer>', 'local_reason': 'Specific reasons why this answer is correct in "
    "this particular case.', 'global_reason': 'General reasons why this answer is correct that can be "
    "applied to other questions.'}"
)


def reflection_request(pred: str | None, truth: str) -> str:
    verdict = "right" if pred == truth else "wrong"
    return (
        f"The agent's response was {verdict}. The correct answer is {truth}. Explain why this is the correct "
        f"answer, following the following JSON format: {_FORMAT}. Respond only with JSON."
    )


def build_prompt(entry: dict, answer: dict) -> str:
    """The paper's critic turn as one transcript, since Devin takes a single prompt."""
    return (
        "You are the critic in a conversation with an agent. Use only the text below. Do not open files "
        "or run tools.\n\n"
        f"[System]\n{SYSTEM_PROMPT}\n\n"
        f"[User]\n{entry['prompt']}\n\n"
        f"[Agent]\n{answer['text']}\n\n"
        f"[User]\n{reflection_request(answer['pred'], entry['y_true'])}"
    )


def parse_reflection(output: str, truth: str) -> dict:
    start = output.find("{")
    if start == -1:
        raise ValueError("no JSON in output")
    data, _ = json.JSONDecoder().raw_decode(output[start:])
    if not {"correct_answer", "local_reason", "global_reason"} <= data.keys():
        raise ValueError(f"missing fields: {sorted(data)}")
    if str(data["correct_answer"]).strip() != truth:
        raise ValueError(f"critic named {data['correct_answer']!r}, expected {truth!r}")
    return {k: str(data[k]) for k in ("correct_answer", "local_reason", "global_reason")}


def critique(entry: dict, answer: dict, model: str, runner) -> dict:
    output = runner(build_prompt(entry, answer), model)
    return {
        "entry_id": entry["entry_id"],
        "model": model,
        "response": answer["text"],
        "reflection": parse_reflection(output, entry["y_true"]),
    }


def run(entries: list[dict], answers: dict, model: str, log: Path, workers: int = 4, runner=devin_runner) -> dict:
    done = {r["entry_id"] for r in read_jsonl(log) if r["model"] == model} if log.exists() else set()
    todo = [e for e in entries if e["entry_id"] not in done]
    failures = 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(critique, e, answers[e["entry_id"]], model, runner): e for e in todo}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"critiquing {model}"):
            try:
                record = future.result()
            except Exception as error:
                failures += 1
                tqdm.write(f"{futures[future]['entry_id']}: {error}")
                continue
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    return {"skipped": len(done), "ran": len(todo) - failures, "failed": failures}


def rewrite_memory(memory: list[dict], records: list[dict], model: str) -> list[dict]:
    """Memory with the critic's entries swapped in; entries it has not critiqued are dropped."""
    new = {r["entry_id"]: r for r in records if r["model"] == model}
    return [
        {**e, "response": new[e["entry_id"]]["response"],
         "reflection": json.dumps(new[e["entry_id"]]["reflection"], ensure_ascii=False, indent=2)}
        for e in memory if e["entry_id"] in new
    ]
