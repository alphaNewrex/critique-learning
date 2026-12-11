from types import SimpleNamespace as NS

from critique_retrieval import answering, judging
from critique_retrieval.io import read_jsonl


def fixture():
    question = {"question_id": "q", "task": "steam", "split": "train", "prompt": "new", "y_true": "1", "options": ["0", "1"]}
    other = question | {"question_id": "t", "split": "test"}
    memory = [{"entry_id": e, "prompt": e, "response": "r", "reflection": "c"} for e in ("near", "best")]
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "near"}, {"entry_id": "best"}]}]
    return [question, other], shortlists, memory


def client(reply='{"choice": 1}', fail=False):
    def create(**kwargs):
        if fail:
            raise RuntimeError("secret detail")
        return NS(
            choices=[NS(message=NS(content=reply))],
            usage=NS(prompt_tokens=9, completion_tokens=3),
        )

    return NS(chat=NS(completions=NS(create=create)))


def test_plans_three_conditions_on_train_questions_only():
    calls = answering.plan_room_check(*fixture(), {"q": {"near": 0.1, "best": 0.9}}, ("steam",), "m")
    assert [(c["condition"], c["entry_id"]) for c in calls] == [
        ("no_memory", None), ("nearest", "near"), ("consensus", "best"),
    ]


def test_plans_the_baselines_on_test_questions_only():
    questions, _, memory = fixture()
    ids = [f"e{i}" for i in range(10)]
    memory = [{"entry_id": e, "prompt": e, "response": "r", "reflection": "c"} for e in ids]
    shortlists = [{"question_id": "t", "candidates": [{"entry_id": e} for e in ids]}]
    calls = answering.plan_test(questions, shortlists, memory, ("steam",), "m")
    assert [c["condition"] for c in calls] == ["no_memory", "nearest", "random", "top3", "top5"]
    assert {c["question_id"] for c in calls} == {"t"}
    assert calls[1]["entry_id"] == "e0" and calls[4]["entry_id"] == ids[:5]
    assert "Example 5:" in calls[4]["prompt"] and "Example 6:" not in calls[4]["prompt"]
    assert calls[2]["entry_id"] == answering.plan_test(questions, shortlists, memory, ("steam",), "m")[2]["entry_id"]


def test_an_unusable_answer_counts_as_wrong():
    call = answering.plan_room_check(*fixture(), {}, ("steam",), "m")[0]
    record = answering.ask(client("I am not sure"), call)
    assert record["pred"] is None and record["correct"] is False


def test_a_rerun_skips_finished_calls_and_retries_failures(tmp_path):
    log = tmp_path / "answers.jsonl"
    calls = answering.plan_room_check(*fixture(), {}, ("steam",), "m")
    assert answering.run(client(fail=True), calls, log, workers=1)["failed"] == 2
    assert answering.run(client(), calls, log, workers=1) == {"skipped": 0, "ran": 2, "failed": 0}
    assert answering.run(client(), calls, log, workers=1)["ran"] == 0
    assert len(read_jsonl(log)) == 2


def test_summary_counts_fixes_and_breaks():
    row = lambda c, q, ok: {
        "model": "m", "task": "t", "condition": c, "question_id": q, "correct": ok,
        "pred": "1", "prompt_tokens": 10,
    }
    records = [row("no_memory", "a", False), row("no_memory", "b", True), row("nearest", "a", True), row("nearest", "b", False)]
    result = answering.summarize(records)["m/t/nearest"]
    assert (result["fixes"], result["breaks"], result["accuracy"]) == (1, 1, 0.5)


def test_consensus_uses_ranks_so_scales_cannot_dominate():
    def record(model, a, b, c):
        scores = [{"entry_id": e, "score": s} for e, s in zip("abc", (a, b, c))]
        return {"question_id": "q", "model": model, "scores": scores}

    records = [record("wide", 0.1, 0.2, 0.9), record("narrow", 0.71, 0.70, 0.69), record("third", 0.2, 0.9, 0.4)]
    result = judging.consensus(records, ["wide", "narrow", "third"])["q"]
    assert result["b"] > result["c"] > 0
    assert result["b"] == 2 / 3


def test_a_scored_model_adds_its_top_pick_and_top_three():
    questions, _, _ = fixture()
    ids = [f"e{i}" for i in range(10)]
    memory = [{"entry_id": e, "prompt": e, "response": "r", "reflection": "c"} for e in ids]
    shortlists = [{"question_id": "t", "candidates": [{"entry_id": e} for e in ids]}]
    scores = {i: n / 10 for n, i in enumerate(ids)}
    calls = answering.plan_test(questions, shortlists, memory, ("steam",), "m", {"laya:x": {"t": scores}})
    by_condition = {c["condition"]: c for c in calls}
    assert by_condition["laya:x"]["entry_id"] == ids[-1]
    assert by_condition["laya:x@3"]["entry_id"] == ids[-1:-4:-1]


def test_outcomes_ask_each_candidate_and_no_memory_and_average_hits():
    from critique_retrieval.answering import NO_MEMORY, outcome_rates, plan_outcomes

    question = {"question_id": "q", "task": "mcr", "split": "train", "prompt": "Q?", "y_true": "1", "options": ["1", "2"]}
    memory = [{"entry_id": e, "prompt": e, "response": "r", "reflection": "x"} for e in ("a", "b")]
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "a"}, {"entry_id": "b"}]}]
    calls = plan_outcomes([question], shortlists, memory, ["mcr"], "m", 2, exclude=lambda q, e: e == "b")
    assert [c["condition"] for c in calls] == ["outcome|none|0", "outcome|none|1", "outcome|a|0", "outcome|a|1"]
    records = [{**c, "correct": c["condition"] != "outcome|a|1"} for c in calls]
    assert outcome_rates(records) == {"q": {NO_MEMORY: 1.0, "a": 0.5}}


def test_robust_can_plan_repeats_without_shuffles():
    from critique_retrieval.answering import plan_robust

    question = {"question_id": "q", "task": "mcr", "split": "test", "prompt": "Option 1: a\nOption 2: b\nOption 3: c\nOption 4: d",
                "y_true": "1", "options": ["1", "2", "3", "4"]}
    memory = [{"entry_id": e, "prompt": e, "response": "r", "reflection": "x"} for e in ("a", "b")]
    calls = plan_robust([question], [], memory, ["mcr"], "m", {"c@2": {"q": ["a", "b"]}}, ("repeat",))
    assert [c["condition"] for c in calls] == ["c@2~repeat1", "c@2~repeat2", "c@2~repeat3"]
    assert all(c["entry_id"] == ["a", "b"] and c["order"] == question["options"] for c in calls)
