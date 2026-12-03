import numpy as np

from critique_retrieval.shortlist import rank, text_key


def entry(name, group="g"):
    return {"entry_id": name, "group": group, "prompt": name}


def table(**vectors):
    return {text_key(k): np.array(v, dtype=float) for k, v in vectors.items()}


def test_orders_by_distance_and_excludes_the_question_itself():
    entries = [entry("q"), entry("far"), entry("near")]
    vectors = table(q=[0, 0], far=[5, 0], near=[1, 0])
    query = {"question_id": "x", "group": "g", "prompt": "q"}
    assert [c["entry_id"] for c in rank(query, entries, vectors, 2)] == ["near", "far"]


def test_excludes_duplicate_prompts_under_another_id():
    entries = [entry("q"), {"entry_id": "copy", "group": "g", "prompt": "q"}, entry("other")]
    vectors = table(q=[0], other=[1])
    query = {"question_id": "x", "group": "g", "prompt": "q"}
    assert [c["entry_id"] for c in rank(query, entries, vectors, 1)] == ["other"]


def test_never_crosses_into_another_users_memory():
    entries = [entry("mine"), entry("theirs", group="other")]
    vectors = table(q=[0], mine=[9], theirs=[1])
    query = {"question_id": "x", "group": "g", "prompt": "q"}
    assert [c["entry_id"] for c in rank(query, entries, vectors, 1)] == ["mine"]


def test_shares_item_reads_only_the_question_part():
    from critique_retrieval.shortlist import shares_item

    a = 'Is user 1 more likely to buy "Portal" or "Doom"? Respond in the format {"choice": 0}.'
    assert shares_item(a, 'Is user 1 more likely to buy "Doom" or "Myst"? Respond {"choice": 0}.')
    assert not shares_item(a, 'Is user 1 more likely to buy "Myst" or "Riven"? Respond {"choice": 0}.')
