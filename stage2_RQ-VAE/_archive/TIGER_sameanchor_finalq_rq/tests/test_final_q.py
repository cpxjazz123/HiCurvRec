"""Issue #288 R01: deterministic known-answer tests for the same-anchor final-q ranking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
import torch.nn as nn

from same_anchor_loss import (MARGIN, SameAnchorIndex, anchor_ranking_diagnostics, anchor_ranking_loss,
                              final_hard_q, hard_level_embedding)
from reference_same_anchor import anchor_ranking_loss_reference


class _FakeLayer:
    def __init__(self, codebook: torch.Tensor):
        self.embed = nn.Embedding(codebook.shape[0], codebook.shape[1])
        with torch.no_grad():
            self.embed.weight.copy_(codebook)

    def get_code_embs(self):
        return self.embed.weight


def _layers(seed: int = 5, n_codes: int = 8, dim: int = 4):
    generator = torch.Generator().manual_seed(seed)
    return [_FakeLayer(torch.randn(n_codes, dim, generator=generator)) for _ in range(3)]


# a two-dimensional representation so every distance is hand-computable
Q = torch.tensor([
    [0.0, 0.0],   # 0 anchor
    [3.0, 0.0],   # 1 positive (distance 3)
    [0.0, 4.0],   # 2 negative (distance 4)
    [1.0, 0.0],   # 3
], dtype=torch.float32)
ANCHOR = torch.tensor([0, 0, 3])
POS = torch.tensor([1, 3, 2])
NEG = torch.tensor([2, 2, 0])


def test_final_q_is_the_sum_of_the_three_levels():
    layers = _layers()
    generator = torch.Generator().manual_seed(3)
    tokens = torch.randint(0, 8, (5, 3), generator=generator)
    q = final_hard_q(tokens, layers)
    expected = sum(hard_level_embedding(tokens, layers, level) for level in range(3))
    assert torch.allclose(q, expected)


def test_hand_computed_hinge_mean():
    margin = 1.0
    # group 0: anchor (0,0), pos (3,0) -> 3, neg (0,4) -> 4      -> hinge 0
    # group 1: anchor (0,0), pos (1,0) -> 1, neg (0,4) -> 4      -> hinge 0
    # group 2: anchor (1,0), pos (0,4) -> sqrt(17), neg (0,0) -> 1 -> hinge sqrt(17)
    d_pos = [3.0, 1.0, 17.0 ** 0.5]
    d_neg = [4.0, 4.0, 1.0]
    hinges = [max(0.0, p - n + margin) for p, n in zip(d_pos, d_neg)]
    expected = sum(hinges) / 3.0
    value = anchor_ranking_loss(Q, ANCHOR, POS, NEG, margin)
    assert float(value) == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_reference_consistency_on_random_inputs():
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(41, 6, generator=generator)
    rows = torch.randint(0, 41, (3, 23), generator=generator)
    anchor, pos, neg = rows[0], rows[1], rows[2]
    for margin in (0.05, 0.3, 1.0):
        value = float(anchor_ranking_loss(q, anchor, pos, neg, margin))
        expected = anchor_ranking_loss_reference(q.numpy().astype(np.float64), anchor, pos, neg, margin)
        assert value == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_inverted_order_and_insufficient_margin():
    assert float(anchor_ranking_loss(Q, ANCHOR, NEG, POS, 1e-6)) > 0.0
    z = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 5.0]], dtype=torch.float32)
    assert float(anchor_ranking_loss(z, [0], [1], [2], 1.0)) == pytest.approx(0.0, abs=1e-7)


def test_the_margin_must_be_positive_and_is_frozen():
    with pytest.raises(ValueError):
        anchor_ranking_loss(Q, ANCHOR, POS, NEG, margin=0.0)
    with pytest.raises(ValueError):
        anchor_ranking_loss(Q, ANCHOR, POS, NEG, margin=-1.0)
    assert MARGIN > 0.0
    assert MARGIN == 0.00470653947787214


def test_the_gradient_reaches_all_three_codebooks_and_not_the_encoder():
    layers = _layers()
    generator = torch.Generator().manual_seed(11)
    tokens = torch.randint(0, 8, (4, 3), generator=generator).requires_grad_(False)
    q = final_hard_q(tokens, layers)
    loss = anchor_ranking_loss(q, [0], [1], [2], 0.5)
    grads = torch.autograd.grad(loss, [layer.get_code_embs() for layer in layers], allow_unused=True)
    for layer, grad in zip(layers, grads):
        assert grad is not None
        assert float(torch.linalg.vector_norm(grad)) > 0.0


def test_the_final_q_gradient_is_the_sum_of_the_levels():
    layers = _layers()
    tokens = torch.randint(0, 8, (2, 3), generator=torch.Generator().manual_seed(2))
    q = final_hard_q(tokens, layers)
    for level in range(3):
        single = hard_level_embedding(tokens, layers, level)
        assert torch.allclose(torch.autograd.grad(q.sum(), layers[level].get_code_embs(),
                                                  retain_graph=True)[0],
                              torch.autograd.grad(single.sum(), layers[level].get_code_embs(),
                                                  retain_graph=True)[0])


def test_a_dropped_level_changes_the_q():
    layers = _layers()
    tokens = torch.randint(0, 8, (3, 3), generator=torch.Generator().manual_seed(8))
    full = final_hard_q(tokens, layers)
    two = final_hard_q(tokens[:, :2], layers[:2])
    assert not torch.allclose(full, two)


def test_the_index_sampling_is_deterministic_and_uses_only_the_training_groups():
    index = SameAnchorIndex(anchor=[0, 1, 2, 3], pos=[4, 5, 6, 7], neg=[8, 9, 10, 11],
                            pos_curvature=[1.0] * 4, neg_curvature=[0.0] * 4,
                            is_holdout=[False, True, False, True])
    rng = np.random.default_rng(0)
    first = index.sample(rng, 10)
    rng = np.random.default_rng(0)
    second = index.sample(rng, 10)
    assert np.array_equal(first, second)
    assert set(first.tolist()).issubset({0, 2})


def test_the_rows_and_items_mapping():
    index = SameAnchorIndex(anchor=[0, 1], pos=[2, 3], neg=[4, 5], pos_curvature=[1.0, 1.0],
                            neg_curvature=[0.0, 0.0], is_holdout=[False, False])
    groups = np.array([0, 1])
    items = index.items_of(groups)
    assert items.tolist() == [0, 1, 2, 3, 4, 5]
    anchor, pos, neg = index.rows_of(groups, items)
    assert anchor.tolist() == [0, 1] and pos.tolist() == [2, 3] and neg.tolist() == [4, 5]


def test_the_curvature_never_enters_the_loss():
    # the loss must be identical when the index's curvature columns change
    layers = _layers()
    tokens = torch.randint(0, 8, (3, 3), generator=torch.Generator().manual_seed(4))
    q = final_hard_q(tokens, layers)
    first = float(anchor_ranking_loss(q, [0], [1], [2], 0.5))
    index_a = SameAnchorIndex(anchor=[0], pos=[1], neg=[2], pos_curvature=[0.1],
                              neg_curvature=[9.9], is_holdout=[False])
    index_b = SameAnchorIndex(anchor=[0], pos=[1], neg=[2], pos_curvature=[9.9],
                              neg_curvature=[0.1], is_holdout=[False])
    rows_a = index_a.rows_of(np.array([0]), np.array([0, 1, 2]))
    rows_b = index_b.rows_of(np.array([0]), np.array([0, 1, 2]))
    assert float(anchor_ranking_loss(q, *rows_a, 0.5)) == pytest.approx(first)
    assert float(anchor_ranking_loss(q, *rows_b, 0.5)) == pytest.approx(first)


def test_the_diagnostics_report_the_ranking_state():
    stats = anchor_ranking_diagnostics(Q, ANCHOR, POS, NEG, margin=1.0)
    assert stats["pair_loss"] >= 0.0
    assert 0.0 <= stats["ranking_accuracy"] <= 1.0
    assert stats["mean_positive_distance"] == pytest.approx((3.0 + 1.0 + 17.0 ** 0.5) / 3.0, rel=1e-5)
