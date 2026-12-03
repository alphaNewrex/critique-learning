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
