"""Regression: the beam selections are deterministic on equal scores (the stable sort)."""
import torch


def _stable_order(scores: torch.Tensor) -> torch.Tensor:
    return torch.sort(scores, dim=-1, descending=True, stable=True)[1]


def test_equal_scores_keep_the_index_order():
    scores = torch.tensor([[1.0, 1.0, 1.0, 0.5]])
    first = _stable_order(scores)
    second = _stable_order(scores)
    assert torch.equal(first, second)
    assert first.tolist() == [[0, 1, 2, 3]]


def test_scores_still_dominate():
    scores = torch.tensor([[0.1, 1.0, 0.1, 0.9]])
    assert _stable_order(scores).tolist() == [[1, 3, 0, 2]]
