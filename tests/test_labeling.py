import math
from types import SimpleNamespace as NS

import pytest

from critique_retrieval import labeling
from critique_retrieval.io import read_jsonl


def tok(token, **top):
    return {"token": token, "top": {k.replace("_", " "): math.log(v) for k, v in top.items()}}


def test_reads_probabilities_from_the_answer_token():
    tokens = [tok("{"), tok('"choice"'), tok(":"), {"token": " 0", "top": {" 0": math.log(0.7), " 1": math.log(0.3)}}, tok("}")]
    result = labeling.parse_choice(tokens, ["0", "1"])
    assert result["pred"] == "0"
    assert result["probabilities"] == pytest.approx({"0": 0.7, "1": 0.3})


def test_adds_up_spacing_variants():
    tokens = [{"token": '{"choice": ', "top": {}}, {"token": "1", "top": {"1": math.log(0.5), " 1": math.log(0.25), "2": math.log(0.25)}}]
    result = labeling.parse_choice(tokens, ["1", "2"])
    assert result["probabilities"] == pytest.approx({"1": 0.75, "2": 0.25})


def test_handles_a_fenced_answer():
    tokens = [{"token": "```json\n", "top": {}}, {"token": '{"choice": ', "top": {}}, {"token": "2", "top": {"2": 0.0}}]
    assert labeling.parse_choice(tokens, ["1", "2"])["pred"] == "2"


@pytest.mark.parametrize("text", ["I cannot say", '{"choice": 9}'])
def test_unusable_answers_are_marked_rather_than_guessed(text):
    assert labeling.parse_choice([{"token": text, "top": {}}], ["0", "1"])["pred"] is None


def question(split="train"):
    return {"question_id": "q", "task": "t", "split": split, "prompt": "Q", "y_true": "0", "options": ["0", "1"]}


def plan():
    memory = [{"entry_id": "e", "prompt": "P", "response": "R", "reflection": "C"}]
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "e"}]}]
    return labeling.plan_calls([question()], shortlists, memory)


def test_plans_only_train_questions():
    assert labeling.plan_calls([question("test")], [], []) == []


def test_plans_repeated_baselines_with_distinct_keys():
    baselines = [c for c in plan() if c["entry_id"] is None]
    assert len(baselines) == 3
    assert len({c["key"] for c in baselines}) == 3


class FakeClient:
    def __init__(self, fail_on=None):
        self.prompts = []
        self.fail_on = fail_on
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        prompt = kwargs["messages"][1]["content"]
        self.prompts.append(prompt)
        if prompt == self.fail_on:
            raise RuntimeError("rate limited")
        top = [NS(token="0", logprob=-0.1), NS(token="1", logprob=-2.4)]
        content = [NS(token='{"choice": ', top_logprobs=[]), NS(token="0", top_logprobs=top)]
        return NS(
            choices=[NS(logprobs=NS(content=content), message=NS(content='{"choice": 0}'))],
            model=kwargs["model"],
            system_fingerprint="fp",
            usage=NS(prompt_tokens=5, completion_tokens=3),
        )


def test_a_rerun_resumes_without_repeating_paid_calls(tmp_path):
    log = tmp_path / "responses.jsonl"
    calls = plan()
    assert labeling.run(FakeClient(), calls, log, workers=1)["failed"] == 0
    client = FakeClient()
    result = labeling.run(client, calls, log, workers=1)
    assert client.prompts == [] and result["skipped"] == len(calls)


def test_failed_calls_are_left_for_the_next_run(tmp_path):
    log = tmp_path / "responses.jsonl"
    calls = plan()
    failing = FakeClient(fail_on=next(c for c in calls if c["entry_id"])["prompt"])
    assert labeling.run(failing, calls, log, workers=1)["failed"] >= 1
    assert all(r["entry_id"] is None for r in read_jsonl(log))
    assert labeling.run(FakeClient(), calls, log, workers=1)["failed"] == 0
    assert {r["key"] for r in read_jsonl(log)} == {c["key"] for c in calls}
