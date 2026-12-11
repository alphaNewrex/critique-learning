import csv

import pytest

from critique_retrieval import memory
from critique_retrieval.config import MODEL


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def raw(tmp_path):
    samples = tmp_path / "data_samples" / "g"
    write_csv(samples / "train.csv", [{"prompt": "tr", "y_true": "1"}])
    write_csv(samples / "test.csv", [{"prompt": "te", "y_true": "0"}])
    log = {"prompt": "tr", "y_true": "1", "responses": "r", "reflections": "c"}
    write_csv(tmp_path / "logs" / "main_results" / MODEL / "g" / "train.csv", [log])
    return tmp_path


def test_memory_holds_only_train_entries(raw):
    train = memory.load_questions(raw, "t", "g", "train")
    entries = memory.load_memory(raw, "t", "g", train)
    assert [e["prompt"] for e in entries] == ["tr"]
    assert entries[0]["reflection"] == "c"


def test_test_questions_carry_no_critique_fields(raw):
    question = memory.load_questions(raw, "t", "g", "test")[0]
    assert set(question) == {"question_id", "task", "group", "split", "prompt", "y_true"}


def test_rejects_a_log_that_does_not_match_the_split(raw):
    train = memory.load_questions(raw, "t", "g", "train")
    train[0]["prompt"] = "different"
    with pytest.raises(ValueError):
        memory.load_memory(raw, "t", "g", train)
