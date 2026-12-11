import pytest

torch = pytest.importorskip("torch")

from critique_retrieval.d3_lora import fit_temperature, soft_loss


def test_soft_loss_is_lowest_at_the_target():
    targets = torch.tensor([0.8, 0.2])
    right = torch.log(torch.tensor([[0.2, 0.8], [0.8, 0.2]]))
    wrong = torch.log(torch.tensor([[0.8, 0.2], [0.2, 0.8]]))
    assert soft_loss(right, targets) < soft_loss(wrong, targets)


def test_fitted_temperature_softens_overconfident_scores():
    targets = torch.full((200,), 0.7)
    scores = torch.tensor([[0.0, 8.0]]).repeat(200, 1)
    assert fit_temperature(scores, targets) > 2.0


def test_standardize_makes_nearer_higher_and_handles_ties():
    from critique_retrieval.d3_lora import standardize

    close = standardize({"near": 1.0, "mid": 2.0, "far": 3.0})
    assert close["near"] > close["mid"] == 0.0 > close["far"]
    assert standardize({"a": 2.0, "b": 2.0}) == {"a": 0.0, "b": 0.0}


def test_list_loss_rewards_ranking_the_best_label_first():
    from critique_retrieval.d3_lora import list_loss

    targets = torch.tensor([0.9, 0.5, 0.1])
    assert list_loss(torch.tensor([3.0, 0.0, -3.0]), targets, 0.1) < list_loss(torch.tensor([-3.0, 0.0, 3.0]), targets, 0.1)


def test_groups_keep_each_question_together_with_its_closeness():
    from critique_retrieval.d3_lora import groups

    rows = [{"question_id": "q", "entry_id": e} for e in ("a", "b")] + [{"question_id": "lone", "entry_id": "c"}]
    items = [([1], 0.9), ([2], 0.1), ([3], 0.5)]
    distances = {"q": {"a": 1.0, "b": 3.0}, "lone": {"c": 1.0}}
    [(sequences, targets, close)] = groups(rows, items, distances)
    assert sequences == [[1], [2]] and targets.tolist() == pytest.approx([0.9, 0.1]) and close[0] > close[1]


def test_add_distance_can_reorder_a_close_call():
    from critique_retrieval.d3_lora import add_distance

    rows = [{"question_id": "q", "scores": {"near": 0.50, "far": 0.52}}]
    shortlists = [{"question_id": "q", "candidates": [{"entry_id": "near", "distance": 1.0}, {"entry_id": "far", "distance": 3.0}]}]
    assert add_distance(rows, shortlists, 0.0, 1.0)[0]["scores"]["far"] > add_distance(rows, shortlists, 0.0, 1.0)[0]["scores"]["near"]
    scores = add_distance(rows, shortlists, 1.0, 1.0)[0]["scores"]
    assert scores["near"] > scores["far"] and all(0 < p < 1 for p in scores.values())
