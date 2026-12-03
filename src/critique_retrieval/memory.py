"""Normalizes the paper's released runs into questions and memory entries.

Questions come from data_samples/, which holds only prompts and labels. Memory
comes from the train logs alone, so a test critique cannot reach any output.
"""

from pathlib import Path

from critique_retrieval.config import MODEL, TASK_DIRS
from critique_retrieval.io import read_csv


def load_questions(raw: Path, task: str, group: str, split: str) -> list[dict]:
    rows = read_csv(raw / "data_samples" / group / f"{split}.csv")
    return [
        {
            "question_id": f"{group}/{split}/{i}",
            "task": task,
            "group": group,
            "split": split,
            "prompt": row["prompt"],
            "y_true": row["y_true"].strip(),
        }
        for i, row in enumerate(rows)
    ]


def load_memory(raw: Path, task: str, group: str, train_questions: list[dict]) -> list[dict]:
    rows = read_csv(raw / "logs" / "main_results" / MODEL / group / "train.csv")
    if [r["prompt"] for r in rows] != [q["prompt"] for q in train_questions]:
        raise ValueError(f"{group}: train log does not match data_samples order")
    entries = []
    for question, row in zip(train_questions, rows):
        if not row["responses"].strip() or not row["reflections"].strip():
            raise ValueError(f"{question['question_id']}: empty response or critique")
        entries.append(
            {
                "entry_id": question["question_id"],
                "task": task,
                "group": group,
                "prompt": row["prompt"],
                "y_true": row["y_true"].strip(),
                "response": row["responses"],
                "reflection": row["reflections"],
            }
        )
    return entries


def build(raw: Path, tasks=None) -> tuple[list[dict], list[dict]]:
    questions, memory = [], []
    for task, groups in TASK_DIRS.items():
        if tasks and task not in tasks:
            continue
        for group in groups:
            train = load_questions(raw, task, group, "train")
            questions += train + load_questions(raw, task, group, "test")
            memory += load_memory(raw, task, group, train)
    options: dict[str, set] = {}
    for entry in memory:
        options.setdefault(entry["task"], set()).add(entry["y_true"])
    for question in questions:
        question["options"] = sorted(options[question["task"]])
    return questions, memory
