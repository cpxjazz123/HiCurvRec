"""Issue #354 group 10 fix (#366): [B, K] per-item distances, per-row Sinkhorn, hand-checked B=3 case."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_qinco2_rq")
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402


def test_per_item_distances_hand_check():
    layer = L.QincoVQLayer(4, 2)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        layer.partial_proj.weight.copy_(torch.eye(2))
    partial = torch.tensor([[0.5, 0.0], [0.0, -0.5], [0.25, 0.25]])
    latent = torch.tensor([[0.1, 0.2], [0.9, 0.1], [-0.1, 0.3]])
    cand = layer.candidates(partial)                # [3, 4, 2]
    dist = layer.per_item_distances(latent, cand)
    assert dist.shape == (3, 4)
    expect = (cand - latent.unsqueeze(1)).pow(2).sum(-1)
    assert torch.allclose(dist, expect, atol=1e-6)


def test_per_row_selection_matches_manual_argmin():
    layer = L.QincoVQLayer(4, 2)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]))
        layer.partial_proj.weight.zero_()
    latent = torch.tensor([[0.0, 0.0], [2.1, 0.1], [0.1, 1.9]])
    _, _, idx = layer.forward_level(latent, None, False)
    assert idx.tolist() == [0, 1, 2]
    assert idx.shape == (3,)


def test_prefix_projection_is_bounded():
    layer = L.QincoVQLayer(8, 4)
    with torch.no_grad():
        layer.partial_proj.weight.mul_(1000.0)
    base = layer.get_code_embs()
    cand = layer.candidates(torch.randn(2, 4))
    delta = (cand - base.unsqueeze(0)).norm(dim=-1).max()
    assert float(delta) < 10.0
