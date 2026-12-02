"""Issue #393: the rotation arm's objective is the original base_rq loss plus the trick.

The trainer must not carry the inherited behaviour-contrastive supervision, and the
rotation layer must keep the author's VJP plus a live codebook update path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_rot4_rq")
sys.path.insert(0, str(TREE))
from model.layers import RotationVQLayer  # noqa: E402


def _reference_rotation(x, xq):
    x = x.view(-1, x.shape[-1]).double()
    xq = xq.view(-1, xq.shape[-1]).double()
    u = x / (x.norm(dim=1, keepdim=True) + 1e-6)
    q_norm = xq.norm(dim=1, keepdim=True)
    q_hat = xq / (q_norm + 1e-6)
    w = ((u + q_hat) / (u + q_hat).norm(dim=1, keepdim=True)).detach()
    pre = x - 2 * (x * w).sum(-1, keepdim=True) * w + 2 * (x * u.detach()).sum(-1, keepdim=True) * q_hat
    return pre * (q_norm / (x.norm(dim=1, keepdim=True) + 1e-6)).detach()


def test_rotation_value_and_vjp_match_the_reference():
    torch.manual_seed(2)
    layer = RotationVQLayer(16, 32, 0.25, -1.0, -1)
    x = torch.randn(5, 32)
    with torch.no_grad():
        idx = layer._indices(layer._distances(x), False)
        xq = layer.get_code_embs()[idx]
    x_ours = x.clone().requires_grad_(True)
    out, _, _, _ = layer(x_ours, False)
    x_ref = x.clone().double().requires_grad_(True)
    ref = _reference_rotation(x_ref, xq)
    assert torch.allclose(out.double(), ref, atol=1e-5)
    g = torch.randn_like(out)
    (out * g).sum().backward()
    (ref * g.double()).sum().backward()
    assert torch.allclose(x_ours.grad.double(), x_ref.grad, atol=1e-4)


def test_selected_codeword_receives_gradient_and_updates():
    torch.manual_seed(3)
    layer = RotationVQLayer(16, 32, 0.25, -1.0, -1)
    x = torch.randn(6, 32)
    before = layer.embed.weight.detach().clone()
    _, parts, _, idx = layer(x, False)
    from losses.quantization import quantization_total
    quantization_total([parts], layer.beta).backward()
    selected = idx.unique()
    assert layer.embed.weight.grad[selected].abs().sum() > 0
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    opt.step()
    assert (layer.embed.weight.detach()[selected] - before[selected]).abs().sum() > 0


def test_trainer_has_no_inherited_behaviour_objective():
    src = (TREE / "train_rqvae.py").read_text()
    for marker in ("behavior_contrastive", "pair_cycle", "curvature_guided_pairs",
                   "behavior_weight", "beh"):
        assert marker not in src, marker
