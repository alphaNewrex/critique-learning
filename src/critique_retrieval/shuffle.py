"""Option shuffling and answer voting for test questions.

Each variant asks the same question with its options in another order, maps the
answer back to the original option, and the variants vote. MCR uses the four
cyclic shifts, so every option sits in every position once. Steam swaps the two
games and asks each order twice. A plain vote repeats the unchanged prompt, which
separates the effect of shuffling from the effect of voting.
"""

import re
from collections import Counter

_OPTION = re.compile(r"^Option (\d+): (.*)$", re.M)
_GAMES = re.compile(r'the game "([^"]+)" or "([^"]+)"')
VARIANTS = 4


def orders(question: dict) -> list[list[str]]:
    """The original labels in their new positions, one list per variant; the first is unchanged."""
    options = question["options"]
    if question["task"] == "steam":
        return [options, options[::-1]] * (VARIANTS // 2)
    return [options[s:] + options[:s] for s in range(VARIANTS)]


def permute(question: dict, order: list[str]) -> str:
    """Rewrites the prompt so position i shows the original option order[i]."""
    prompt = question["prompt"]
    if question["task"] == "steam":
        games = dict(zip(question["options"], _GAMES.search(prompt).groups()))
        return _GAMES.sub(lambda _: f'the game "{games[order[0]]}" or "{games[order[1]]}"', prompt, count=1)
    texts = {label: text for label, text in _OPTION.findall(prompt)}
    lines = iter(f"Option {position}: {texts[label]}" for position, label in zip(question["options"], order))
    return _OPTION.sub(lambda _: next(lines), prompt)


def relabel(question: dict, order: list[str]) -> dict:
    """The question as one variant shows it, with y_true in the variant's labels."""
    return {**question, "prompt": permute(question, order), "y_true": question["options"][order.index(question["y_true"])]}


def original(pred: str | None, order: list[str], options: list[str]) -> str | None:
    return None if pred is None else order[options.index(pred)]


def ensembles(records: list[dict], condition: str, questions: dict) -> dict[str, dict[str, dict[str, bool]]]:
    """Correctness per task and question for the single run, the shuffled vote and the plain vote.

    Questions missing any variant are skipped, so all three cover the same questions.
    """
    runs = {}
    for r in records:
        base, _, variant = r["condition"].partition("~")
        if base == condition:
            runs[(r["question_id"], variant)] = r
    result = {}
    for (question_id, variant), first in runs.items():
        if variant:
            continue
        options = questions[question_id]["options"]
        answers = {}
        for kind in ("shuffle", "repeat"):
            group = [first] + [runs.get((question_id, f"{kind}{i}")) for i in range(1, VARIANTS)]
            if None in group:
                break
            answers[kind] = vote([original(r["pred"], r.get("order", options), options) for r in group])
        else:
            result.setdefault(first["task"], {})[question_id] = {
                "single": first["correct"],
                **{kind: answer == first["y_true"] for kind, answer in answers.items()},
            }
    return result


def repeat_means(records: list[dict], condition: str) -> dict[str, dict[str, float]]:
    """Each question's accuracy averaged over its unchanged runs, per task. Only questions
    with all VARIANTS runs count, so every condition averages the same number of runs."""
    runs = {}
    for r in records:
        base, _, variant = r["condition"].partition("~")
        if base == condition and (not variant or variant.startswith("repeat")):
            runs.setdefault((r["task"], r["question_id"]), []).append(r["correct"])
    result = {}
    for (task, question_id), hits in runs.items():
        if len(hits) == VARIANTS:
            result.setdefault(task, {})[question_id] = sum(hits) / VARIANTS
    return result


def vote(answers: list[str | None]) -> str | None:
    """The most common answer; ties go to the earliest answer among the tied, so the unchanged prompt wins."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None
    best = max(counts.values())
    return next(a for a in answers if counts.get(a) == best)
