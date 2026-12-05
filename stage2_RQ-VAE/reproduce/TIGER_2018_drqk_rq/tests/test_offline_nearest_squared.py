"""Issue #711: DRQ offline nearest centroids use direct squared differences.

The float32 norm expansion makes ||(1, 2^-13)||^2 round to 1.  With centroids
c0=(1, 2^-13), c1=(1, 0) both expansion distances are zero, so argmin picks c0
for the residual r=(1, 0); direct squared differences are [2^-26, 0] and pick
c1.  This test exercises the VQ layer, RQVAE.get_indices, and the real
sklearn fit path.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
from model import RQVAE, VQLayer  # noqa: E402


def _cfg(layers: int = 1):
    return SimpleNamespace(hidden_sizes=(2,), codebook_num=layers,
                           codebook_size=tuple([2] * layers), codebook_dim=2,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _centroids():
    return torch.tensor([[1.0, 2.0 ** -13], [1.0, 0.0]], dtype=torch.float32)


def _direct(latent, centers):
    return (latent[:, None, :] - centers[None, :, :]).pow(2).sum(-1)


def _old_expansion(latent, centers):
    return (latent.pow(2).sum(-1, keepdim=True)
            - 2 * latent @ centers.t()
            + centers.pow(2).sum(-1, keepdim=True).t())


def test_vq_layer_distance_counterexample():
    layer = VQLayer(2, 2)
    layer.embed.weight.data.copy_(_centroids())
    residual = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    direct = _direct(residual, layer.get_code_embs())
    old = _old_expansion(residual, layer.get_code_embs())
    assert abs(float(direct[0, 0]) - 2.0 ** -26) <= 1e-12
    assert float(direct[0, 1]) == 0.0
    assert float(old[0, 0]) == 0.0 and float(old[0, 1]) == 0.0
    assert int(torch.argmin(old, dim=-1).item()) == 0
    assert int(torch.argmin(direct, dim=-1).item()) == 1
    assert int(torch.argmin(layer._distances(residual), dim=-1).item()) == 1


def test_get_indices_counterexample():
    torch.manual_seed(1)
    model = RQVAE(_cfg(1), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.vq_layers[0].embed.weight.data.copy_(_centroids())
    residual = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    assert model.get_indices(residual).tolist() == [[1]]


def test_real_residual_kmeans_assignment_and_next_residual():
    torch.manual_seed(2)
    model = RQVAE(_cfg(1), in_dim=2).eval()
    model.encoder = nn.Identity()
    embeddings = _centroids()
    drqk.residual_kmeans_refit(model, embeddings, seed=42)
    centers = [layer.get_code_embs().detach().clone()
               for layer in model.rq.vq_layers]

    residual = embeddings.clone()
    expected = []
    for center in centers:
        idx = torch.argmin(_direct(residual, center), dim=-1)
        expected.append(idx)
        residual = residual - center[idx]
    expected_tokens = torch.stack(expected, dim=-1)
    got = model.get_indices(embeddings)
    assert torch.equal(got, expected_tokens)

    old = []
    residual = embeddings.clone()
    for center in centers:
        idx = torch.argmin(_old_expansion(residual, center), dim=-1)
        old.append(idx)
        residual = residual - center[idx]
    old_tokens = torch.stack(old, dim=-1)
    assert not torch.equal(old_tokens, expected_tokens)
