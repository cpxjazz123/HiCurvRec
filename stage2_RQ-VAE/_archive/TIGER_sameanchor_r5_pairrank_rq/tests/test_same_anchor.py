"""Issue #287 round 2: the deterministic known-answer tests for the same-anchor L1 ranking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
import torch.nn as nn

from same_anchor_loss import (LEVEL, MARGIN, SameAnchorIndex, anchor_ranking_diagnostics,
                              anchor_ranking_loss, hard_level_embedding)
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
    layers = _layers()
    generator = torch.Generator().manual_seed(17)
    tokens = torch.randint(0, 8, (41, 3), generator=generator)
    q = hard_level_embedding(tokens, layers, LEVEL)
    groups = 19
    anchor = torch.randint(0, 41, (groups,), generator=generator)
    pos = torch.randint(0, 41, (groups,), generator=generator)
    neg = torch.randint(0, 41, (groups,), generator=generator)
    value = float(anchor_ranking_loss(q, anchor, pos, neg, 0.05))
    expected = anchor_ranking_loss_reference(q.detach().numpy().astype(np.float64),
                                            anchor.numpy(), pos.numpy(), neg.numpy(), 0.05)
    assert value == pytest.approx(expected, rel=1e-5, abs=1e-6)
    production = anchor_ranking_diagnostics(q, anchor, pos, neg, 0.05)
    assert production['pair_loss'] == pytest.approx(value, rel=1e-5, abs=1e-6)


def test_the_supervised_vector_is_the_selected_l1_codeword():
    layers = _layers()
    tokens = torch.tensor([[3, 1, 7], [5, 2, 0]], dtype=torch.long)
    q = hard_level_embedding(tokens, layers, LEVEL)
    for item in range(2):
        expected = layers[LEVEL].get_code_embs()[tokens[item, LEVEL]]
        assert torch.allclose(q[item], expected, rtol=0, atol=0)


def test_only_the_supervised_level_carries_the_pair_gradient():
    angles = torch.arange(8, dtype=torch.float32) * (2.0 * torch.pi / 8.0)
    circle = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    layers = [_FakeLayer(circle) for _ in range(3)]
    tokens = torch.tensor([[0, 0, 0], [4, 4, 4], [0, 0, 0], [1, 1, 1]], dtype=torch.long)
    q = hard_level_embedding(tokens, layers, LEVEL)
    value = anchor_ranking_loss(q, [0], [1], [2], margin=0.25)
    assert float(value) > 0.0
    value.backward()
    for level, layer in enumerate(layers):
        grad = layer.embed.weight.grad
        if level == LEVEL:
            assert grad is not None and torch.count_nonzero(grad).item() > 0, level
        else:
            assert grad is None or torch.count_nonzero(grad).item() == 0, level


def test_the_curvature_columns_are_not_an_input():
    layers = _layers()
    tokens = torch.tensor([[0, 1, 2], [3, 4, 5], [0, 1, 2], [6, 7, 3]], dtype=torch.long)
    q = hard_level_embedding(tokens, layers, LEVEL)
    index_a = SameAnchorIndex(anchor=[0], pos=[1], neg=[2], pos_curvature=[1.0], neg_curvature=[0.0],
                              is_holdout=[False])
    index_b = SameAnchorIndex(anchor=[0], pos=[1], neg=[2], pos_curvature=[-99.0], neg_curvature=[123.0],
                              is_holdout=[False])
    value_a = float(anchor_ranking_loss(q, index_a.anchor, index_a.pos, index_a.neg, 0.05))
    value_b = float(anchor_ranking_loss(q, index_b.anchor, index_b.pos, index_b.neg, 0.05))
    assert value_a == value_b


def test_the_margin_must_be_positive_and_is_frozen():
    layers = _layers()
    tokens = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    q = hard_level_embedding(tokens, layers, LEVEL)
    with pytest.raises(ValueError):
        anchor_ranking_loss(q, [0], [1], [2], margin=0.0)
    with pytest.raises(ValueError):
        anchor_ranking_loss(q, [0], [1], [2], margin=-1.0)
    assert MARGIN > 0.0
    assert MARGIN == 0.002109222114086151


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
