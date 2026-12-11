import json
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from tqdm import tqdm

from retrieval import data

SYSTEM_PROMPT = "You are a helpful, wise, and knowledgeable assistant."
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPEN_ROUTER_API_KEY"])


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


def plan(questions, extra):
    rng = random.Random(0)
    calls = []
    for q in questions:
        if q["split"] != "train":
            continue
        calls += [(q, None, r) for r in range(3)]
        for entry in q["pool"]:
            calls.append((q, entry, 0))
            if rng.random() < extra:
                calls.append((q, entry, 1))
    return calls



def ask(call, memory):
    q, entry, repeat = call
    response = client.chat.completions.create(
        model=f"openai/{data.MODEL}",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt(q["prompt"], memory.get(entry))},
        ],
        temperature=0,
        max_tokens=32,
        logprobs=True,
        top_logprobs=5,
        extra_body={"provider": {"require_parameters": True}},
    ).model_dump()
    choice = response["choices"][0]
    answer = next(t for t in choice["logprobs"]["content"] if t["token"].strip(' "').isdigit())
    top = {t["token"]: t["logprob"] for t in answer["top_logprobs"]}
    return {
        "question": q["id"],
        "entry": entry,
        "repeat": repeat,
        "y_true": q["y_true"],
        "pred": answer["token"].strip(' "'),
        "p_correct": sum(math.exp(lp) for token, lp in top.items() if token.strip(' "') == q["y_true"]),
        "top": top,
        "text": choice["message"]["content"],
        "prompt_tokens": response["usage"]["prompt_tokens"],
    }


def main(flipped=False, limit=None):
    questions, memory = data.load_steam()
    log = data.FLIPPED if flipped else data.RESPONSES
    if flipped:
        questions = [data.flip(q) for q in questions]
    done = {(r["question"], r["entry"], r["repeat"]) for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())} if log.exists() else set()
    todo = [c for c in plan(questions, 0 if flipped else 0.1) if (c[0]["id"], c[1], c[2]) not in done][:limit]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(8) as pool:
        for record in tqdm(pool.map(lambda c: ask(c, memory), todo), total=len(todo)):
            f.write(json.dumps(record) + "\n")
            f.flush()


if __name__ == "__main__":
    args = sys.argv[1:]
    main("flip" in args, next((int(a) for a in args if a.isdigit()), None))
