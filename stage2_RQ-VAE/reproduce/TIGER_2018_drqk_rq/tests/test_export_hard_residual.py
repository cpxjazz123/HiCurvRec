"""Issue #712: DRQ export must subtract the hard-lookup centroid exactly.

Float32 counterexample: r=2^-24, first centroid c=1+2^-23.  Direct r-c rounds
to -1, so the second-level centroids -1 and -1+2^-24 select index 0.  The old
STE value x + (c-x).detach() rounds r + 1 to 1, leaving the next residual
-1+2^-24 and selecting index 1.  Training must keep the STE gradient.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(1,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=1,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _model():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=1).eval()
    model.encoder = nn.Identity()
    first = torch.tensor([[1.0 + 2.0 ** -23], [100.0], [200.0], [300.0]])
    second = torch.tensor([[-1.0], [-1.0 + 2.0 ** -24], [50.0], [80.0]])
    third = torch.tensor([[0.5], [1.5], [2.5], [3.5]])
    for layer, values in zip(model.rq.vq_layers, (first, second, third)):
        layer.embed.weight.data.copy_(values)
    return model


def _direct_tokens(model, latent):
    residual = latent.clone()
    tokens = []
    for layer in model.rq.vq_layers:
        centers = layer.get_code_embs().detach()
        dist = (residual[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
        idx = torch.argmin(dist, dim=-1)
        tokens.append(idx)
        residual = residual - centers[idx]
    return torch.stack(tokens, dim=-1)


def test_export_uses_hard_lookup_residual():
    model = _model()
    latent = torch.tensor([[2.0 ** -24]])
    expected = _direct_tokens(model, latent)
    assert expected.tolist() == [[0, 0, 0]]
    got = model.get_indices(latent)
    assert got.tolist() == [[0, 0, 0]]

    # Old value path, for the evidence that the counterexample is real.
    first = model.rq.vq_layers[0].get_code_embs()[0]
    ste = latent + (first - latent).detach()
    old_residual = latent - ste
    assert old_residual.tolist() == [[-1.0 + 2.0 ** -24]]
    second_centers = model.rq.vq_layers[1].get_code_embs()
    old_second = torch.argmin(
        (old_residual[:, None, :] - second_centers[None, :, :]).pow(2).sum(-1),
        dim=-1)
    assert int(old_second) == 1


def test_reload_reproduces_exact_tokens(tmp_path):
    model = _model()
    latent = torch.tensor([[2.0 ** -24]])
    token = model.get_indices(latent)
    path = tmp_path / "model.pth"
    torch.save(model.state_dict(), path)
    loaded = RQVAE(_cfg(), in_dim=1).eval()
    loaded.encoder = nn.Identity()
    loaded.load_state_dict(torch.load(path, map_location="cpu"))
    assert torch.equal(loaded.get_indices(latent), token)
    assert torch.equal(token, _direct_tokens(loaded, latent))


def test_training_still_uses_straight_through_gradient():
    model = _model()
    model.train()
    latent = torch.tensor([[2.0 ** -24]], requires_grad=True)
    quantized, _, _, _ = model.rq(latent)
    quantized.sum().backward()
    assert latent.grad is not None
    assert torch.equal(latent.grad, torch.ones_like(latent.grad))
