import json

import pytest

from critique_retrieval import judging
from critique_retrieval.io import read_jsonl


def entry(i):
    return {"entry_id": f"e{i}", "prompt": f"past {i}", "response": "r", "reflection": "c", "y_true": "SECRET-E"}


def fixture(split="train"):
    question = {"question_id": "q", "task": "t", "split": split, "prompt": "new", "y_true": "SECRET-Q"}
    shortlist = {"question_id": "q", "candidates": [{"entry_id": f"e{i}"} for i in range(10)]}
    return [question], [shortlist], [entry(i) for i in range(10)]


def answer(entry_ids, score=0.5):
    rankings = [{"candidate": n + 1, "score": score, "reason": "x"} for n in range(len(entry_ids))]
    return json.dumps({"rankings": rankings})


def test_profile_instructions_drop_the_frontmatter():
    text = judging.profile_instructions()
    assert text.startswith("You judge past examples")
    assert "allowed-tools" not in text


def test_prompt_never_contains_a_label():
    task = judging.build_tasks(*fixture())[0]
    prompt = judging.build_prompt("instructions", task)
    assert "SECRET" not in prompt


def test_only_train_questions_become_tasks():
    assert judging.build_tasks(*fixture("test")) == []


def test_candidate_order_hides_similarity_rank_and_is_stable():
    first = judging.build_tasks(*fixture())[0]["entry_ids"]
    assert first != [f"e{i}" for i in range(10)]
    assert first == judging.build_tasks(*fixture())[0]["entry_ids"]


def test_scores_map_back_to_shuffled_entries():
    scores = judging.parse_judgment('note {"rankings": [{"candidate": 2, "score": 1, "reason": "r"}, {"candidate": 1, "score": 0}]}', ["a", "b"])
    assert {s["entry_id"]: s["score"] for s in scores} == {"a": 0.0, "b": 1.0}


@pytest.mark.parametrize("output", [
    "no json",
    '{"rankings": [{"candidate": 1, "score": 0.5}]}',
    '{"rankings": [{"candidate": 1, "score": 0.5}, {"candidate": 1, "score": 0.5}]}',
    '{"rankings": [{"candidate": 1, "score": 2}, {"candidate": 2, "score": 0.5}]}',
])
def test_bad_output_is_rejected(output):
    with pytest.raises(ValueError):
        judging.parse_judgment(output, ["a", "b"])


def test_a_rerun_skips_finished_questions_for_that_model_only(tmp_path):
    log = tmp_path / "judgments.jsonl"
    tasks = judging.build_tasks(*fixture())
    calls = []

    def runner(prompt, model):
        calls.append(model)
        return answer(tasks[0]["entry_ids"])

    judging.run(tasks, "a", log, workers=1, runner=runner)
    judging.run(tasks, "a", log, workers=1, runner=runner)
    judging.run(tasks, "b", log, workers=1, runner=runner)
    assert calls == ["a", "b"]
    assert len(read_jsonl(log)) == 2


def test_failed_questions_are_left_for_the_next_run(tmp_path):
    log = tmp_path / "judgments.jsonl"
    tasks = judging.build_tasks(*fixture())

    def broken(prompt, model):
        return "not json"

    assert judging.run(tasks, "a", log, workers=1, runner=broken)["failed"] == 1
    assert not log.read_text()


def record(question, model, scores):
    return {
        "question_id": question, "task": "t", "model": model,
        "scores": [{"entry_id": k, "score": v, "reason": ""} for k, v in scores.items()],
    }


def test_compare_measures_agreement_and_similarity_copying():
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "a"}, {"entry_id": "b"}, {"entry_id": "c"}]}]
    records = [
        record("q", "m1", {"a": 0.9, "b": 0.5, "c": 0.1}),
        record("q", "m2", {"a": 0.1, "b": 0.5, "c": 0.9}),
        record("q", "m3", {"a": 0.8, "b": 0.6, "c": 0.2}),
    ]
    result = judging.compare(records, shortlists, ["m1", "m2", "m3"])["t"]
    assert result["pairs"]["m1 vs m2"] == {"spearman": pytest.approx(-1.0), "same_top": 0.0}
    assert result["pairs"]["m1 vs m3"] == {"spearman": pytest.approx(1.0), "same_top": 1.0}
    assert result["models"]["m1"]["picks_nearest"] == 1.0
    assert result["models"]["m2"]["picks_nearest"] == 0.0
    assert result["all_same_top"] == 0.0


def test_compare_uses_only_questions_every_model_scored():
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "a"}]}]
    records = [record("q", "m1", {"a": 0.5})]
    assert judging.compare(records, shortlists, ["m1", "m2"]) == {}


def test_consensus_reranks_after_excluding_entries():
    records = [
        record("q", "m1", {"a": 0.9, "b": 0.5, "c": 0.1}),
        record("q", "m2", {"a": 0.8, "b": 0.2, "c": 0.4}),
    ]
    result = judging.consensus(records, ["m1", "m2"], exclude=lambda q, e: e == "a")
    assert result == {"q": {"b": 0.5, "c": 0.5}}
    assert judging.consensus(records, ["m1", "m2"], exclude=lambda q, e: e != "a") == {}
