from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESPONSES = ROOT / "logs/retrieval/steam_responses.jsonl"
RANKS = ROOT / "logs/retrieval/steam_stella_rank.json"
MODEL = "gpt-4o-mini-2024-07-18"
SYSTEM_PROMPT = "You are a helpful, wise, and knowledgeable assistant."


def load_steam():
    questions, memory = [], {}
    for user in range(1, 11):
        group = f"steam_sample_{user}"
        train = pd.read_csv(ROOT / "logs/main_results" / MODEL / group / "train.csv", dtype=str, keep_default_na=False)
        test = pd.read_csv(ROOT / "data_samples" / group / "test.csv", dtype=str, keep_default_na=False)
        ids = [f"{group}/train/{i}" for i in range(len(train))]
        for mid, row in zip(ids, train.to_dict("records")):
            memory[mid] = {"prompt": row["prompt"], "y_true": row["y_true"], "response": row["responses"], "reflection": row["reflections"]}
        for mid in ids:
            pool = [m for m in ids if memory[m]["prompt"] != memory[mid]["prompt"]]
            questions.append({"id": mid, "split": "train", "prompt": memory[mid]["prompt"], "y_true": memory[mid]["y_true"], "pool": pool})
        for i, row in enumerate(test.to_dict("records")):
            questions.append({"id": f"{group}/test/{i}", "split": "test", "prompt": row["prompt"], "y_true": row["y_true"], "pool": ids})
    return questions, memory


def prompt(question, example=None):
    if example is None:
        return question
    return (
        "Here are some examples that may be useful:\n\n"
        "Example 1:\n"
        f"Question: {example['prompt']}\n"
        f"Agent Response: {example['response']}\n"
        f"Reflection: {example['reflection']}\n"
        "\n"
        f"\nHere is your final question. Make sure to learn from these past examples!\n{question}"
    )
