"""Issue #287 round 3: the straight-through gradient path of the same-anchor L1 ranking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn as nn

from same_anchor_loss import LEVEL, anchor_ranking_loss, hard_level_embedding, ste_level_embedding


class _FakeSTELayer:
    """A minimal VQ level with the Sinkhorn assignment the production path uses."""

    def __init__(self, codebook: torch.Tensor):
        self.embed = nn.Embedding(codebook.shape[0], codebook.shape[1])
        with torch.no_grad():
            self.embed.weight.copy_(codebook)
        self.sk_epsilon = 0.003
        self.sk_iters = 5

    def get_code_embs(self):
        return self.embed.weight

    def _distances(self, latent):
        return torch.cdist(latent, self.get_code_embs())

    def center_distance(self, distances):
        max_distance = distances.max()
        min_distance = distances.min()
        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        if not bool(amplitude > 0):
            raise ValueError("Cannot center a constant distance matrix.")
        return (distances - middle) / amplitude

    def sinkhorn(self, distances, epsilon=0.003, iterations=5):
        q = torch.exp(-distances / epsilon)
        batch, size = q.shape
        q = q / q.sum(-1, keepdim=True).sum(-2, keepdim=True)
        for _ in range(iterations):
            q = q / q.sum(0, keepdim=True)
            q = q / size
            q = q / q.sum(1, keepdim=True)
            q = q / batch
        return q * batch


def test_the_ste_forward_value_is_the_hard_selected_codeword():
    layers = [_FakeSTELayer(torch.randn(8, 4)) for _ in range(3)]
    tokens = torch.tensor([[2, 1, 0], [5, 3, 4]], dtype=torch.long)
    encoded = torch.randn(2, 4, requires_grad=True)
    hard = hard_level_embedding(tokens, layers, LEVEL)
    ste = ste_level_embedding(encoded, layers[LEVEL], tokens, LEVEL)
    assert torch.allclose(ste, hard, rtol=0, atol=1e-6)


def test_the_ste_path_reaches_the_encoder_and_only_the_l1_codebook():
    layer = _FakeSTELayer(torch.randn(8, 4))  # the supervised level
    tokens = torch.tensor([[0, 1, 2], [4, 5, 6], [0, 1, 2], [7, 3, 1]], dtype=torch.long)
    encoded = torch.randn(4, 4, requires_grad=True)
    ste = ste_level_embedding(encoded, layer, tokens, LEVEL)
    value = anchor_ranking_loss(ste, [0], [1], [2], margin=0.05)
    assert float(value) > 0.0
    value.backward()
    assert encoded.grad is not None
    assert torch.count_nonzero(encoded.grad).item() > 0
    grad = layer.embed.weight.grad
    assert grad is not None and torch.count_nonzero(grad).item() > 0


def test_a_level_out_of_range_is_rejected():
    layers = [_FakeSTELayer(torch.randn(8, 4)) for _ in range(3)]
    tokens = torch.tensor([[0, 1, 2]], dtype=torch.long)
    with pytest.raises(IndexError):
        hard_level_embedding(tokens, layers, 3)


def test_the_differentiable_sinkhorn_agrees_with_the_production_one():
    from same_anchor_loss import differentiable_sinkhorn
    layer = _FakeSTELayer(torch.randn(8, 4))
    distances = layer._distances(torch.randn(5, 4))
    centered = layer.center_distance(distances).double()
    production = layer.sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
    twin = differentiable_sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
    assert torch.allclose(production, twin, rtol=1e-9, atol=1e-12)
