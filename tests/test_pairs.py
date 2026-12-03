import pytest

from critique_retrieval import pairs


def record(question, entry, p, correct=True, repeat=0):
    return {
        "question_id": question, "entry_id": entry, "task": "t", "repeat": repeat, "y_true": "0",
        "probabilities": {"0": p, "1": 1 - p}, "correct": correct,
    }


def test_splits_are_stable_and_cover_every_question():
    ids = [f"q{i}" for i in range(200)]
    splits = pairs.assign_splits(ids)
    assert splits == pairs.assign_splits(list(reversed(ids)))
    assert set(splits) == set(ids)
    assert sum(v == "train" for v in splits.values()) == 140


def test_delta_compares_with_the_mean_baseline():
    records = [record("q", None, 0.4), record("q", None, 0.6, repeat=1), record("q", "e", 0.9)]
    built = pairs.build_pairs(records)
    assert len(built) == 1
    assert built[0]["delta"] == pytest.approx(0.4)


def test_unparsed_responses_produce_no_pair():
    bad = record("q", "e", 0.9) | {"probabilities": None}
    assert pairs.build_pairs([record("q", None, 0.5), bad]) == []


def test_noise_margin_uses_repeated_calls_only():
    records = [record("q", None, 0.5), record("q", None, 0.6, repeat=1), record("r", "e", 0.9)]
    assert pairs.noise_margin(records) == pytest.approx(0.1)


def test_export_keeps_each_question_in_one_split_and_drops_noise():
    questions = {f"q{i}": {"prompt": f"Q{i}"} for i in range(50)}
    entries = {e: {"prompt": "P", "response": "R", "reflection": "C"} for e in ("a", "b", "c")}
    labeled = [
        {"question_id": q, "entry_id": e, "delta": d}
        for q in questions for e, d in zip("abc", (0.5, -0.5, 0.01))
    ]
    result = pairs.export_rows(labeled, 0.05, questions, entries)
    assert result["dropped"] == 50
    states = {
        split: {row["state"].split("\n")[0] for row in rows}
        for split, rows in result["rows"].items()
    }
    names = list(states)
    assert all(not states[a] & states[b] for a in names for b in names if a != b)


def test_room_report_counts_each_method():
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "a"}, {"entry_id": "b"}]}]
    records = [record("q", None, 0.1, False), record("q", "a", 0.1, False), record("q", "b", 0.9, True)]
    room = pairs.room_report(records, shortlists)["t"]
    assert room == {
        "questions": 1, "no_memory": 0.0, "nearest": 0.0, "random": 0.5,
        "best_of_list": 1.0, "example_changes_outcome": 1.0,
    }


def test_reasoned_export_keeps_questions_whole_and_targets_sum_to_one():
    consensus = {f"q{i}": {"a": 0.25, "b": 0.75} for i in range(40)}
    questions = {q: {"prompt": q} for q in consensus}
    entries = {e: {"prompt": "P", "response": "R", "reflection": "C"} for e in "ab"}
    rows = pairs.export_reasoned_rows(consensus, questions, entries)
    seen = {split: {r["question_id"] for r in values} for split, values in rows.items()}
    assert sum(len(v) for v in seen.values()) == 40
    gold = rows["train"][0]["gold"]["helpful"]["probabilities"]
    assert gold["true"] + gold["false"] == 1
