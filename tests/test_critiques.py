import json

import pytest

from critique_retrieval import critiques

ENTRY = {"entry_id": "m/train/0", "task": "mcr", "prompt": "Sort them.", "y_true": "3", "response": "old", "reflection": "old"}
ANSWER = {"text": '{"choice": 2}', "pred": "2"}


def test_prompt_tells_the_critic_the_answer_was_wrong():
    prompt = critiques.build_prompt(ENTRY, ANSWER)
    assert "The agent's response was wrong. The correct answer is 3." in prompt
    assert prompt.index("Sort them.") < prompt.index('{"choice": 2}')


def test_reflection_must_name_the_gold_answer():
    good = '{"correct_answer": "3", "local_reason": "a", "global_reason": "b"}'
    assert critiques.parse_reflection("Sure. " + good, "3")["global_reason"] == "b"
    with pytest.raises(ValueError):
        critiques.parse_reflection(good.replace('"3"', '"2"'), "3")


def test_rewrite_swaps_text_and_drops_uncritiqued_entries():
    record = {"entry_id": "m/train/0", "model": "x", "response": "new",
              "reflection": {"correct_answer": "3", "local_reason": "a", "global_reason": "b"}}
    other = {**ENTRY, "entry_id": "m/train/1"}
    [entry] = critiques.rewrite_memory([ENTRY, other], [record], "x")
    assert entry["response"] == "new" and json.loads(entry["reflection"])["correct_answer"] == "3"
    assert entry["prompt"] == ENTRY["prompt"]
