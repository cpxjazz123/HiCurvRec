"""Issue #542: non-commutative product-manifold composition of RQ codes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

torch.set_num_threads(1)

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import gyrocompose as GY  # noqa: E402
from model import RQVAE  # noqa: E402


def _config(in_dim=64, hidden=(8, 16), codebook_dim=32):
    return SimpleNamespace(hidden_sizes=hidden, codebook_num=3,
                           codebook_size=(8, 8, 8), codebook_dim=codebook_dim,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _model(seed=0):
    torch.manual_seed(seed)
    model = RQVAE(_config(), in_dim=64)
    for item in model.modules():
        if isinstance(item, nn.Linear):
            nn.init.xavier_normal_(item.weight)
            if item.bias is not None:
                nn.init.zeros_(item.bias)
    return model


def _levels(seed=0, scale=1.0):
    torch.manual_seed(seed)
    return [torch.randn(24, 32) * scale for _ in range(3)]


def test_cold_and_zero_curvature_reduce_to_the_euclidean_sum():
    levels = _levels(1)
    q_euc = levels[0] + levels[1] + levels[2]
    cold = GY.compose_levels(levels, torch.full((4,), 0.3), cold_curvature=True)
    assert torch.equal(cold["q"], q_euc)
    warm = GY.compose_levels(levels, torch.zeros(4), cold_curvature=False)
    assert torch.allclose(warm["q"], q_euc, atol=1e-5, rtol=1e-6)


def test_branches_are_continuous_at_the_zero_band():
    levels = _levels(2)
    center = GY.compose_levels(levels, torch.zeros(4), cold_curvature=False)["q"]
    for value in (1e-5, -1e-5, 5e-5, -5e-5):
        q = GY.compose_levels(levels, torch.full((4,), value), cold_curvature=False)["q"]
        assert torch.allclose(q, center, atol=2e-3, rtol=1e-4), value


def test_extreme_radius_keeps_the_denominator_and_is_finite():
    levels = [torch.randn(8, 32) for _ in range(3)]
    levels = [code * (1e3 / code.norm(dim=-1, keepdim=True)) for code in levels]
    for c in ([-0.45] * 4, [0.45] * 4, [-0.3, 0.3, -0.2, 0.2]):
        levels_g = [code.clone().requires_grad_(True) for code in levels]
        result = GY.compose_levels(levels_g, torch.tensor(c), cold_curvature=False)
        assert bool(torch.isfinite(result["q"]).all())
        assert float(result["denominator_min"]) >= 0.35
        result["q"].square().mean().backward()
        assert all(bool(torch.isfinite(code.grad).all()) for code in levels_g)


def test_composition_is_noncommutative_and_sign_sensitive():
    levels = _levels(3)
    c = torch.full((4,), 0.4)
    forward_order = GY.compose_levels(levels, c, cold_curvature=False)["q"]
    reverse_order = GY.compose_levels(levels[::-1], c, cold_curvature=False)["q"]
    assert not torch.allclose(forward_order, reverse_order, atol=1e-6)
    # Orthogonal parent/child codes in block 0: c<0 must raise the parent weight
    # and lower the child weight; c>0 must do the opposite.
    u = torch.zeros(1, 32)
    v = torch.zeros(1, 32)
    u[0, 0] = 1.0
    v[0, 1] = 0.7 / 2 ** 0.5
    v[0, 2] = 0.7 / 2 ** 0.5
    zero = torch.zeros(1, 32)
    u_dir = u[0] / u[0].norm()
    v_dir = v[0] / v[0].norm()
    def coefficients(cvalue):
        q = GY.compose_levels([u, v, zero], torch.full((4,), cvalue),
                              cold_curvature=False)["q"][0]
        return float(q @ u_dir), float(q @ v_dir)
    base_u, base_v = coefficients(0.0)
    neg_u, neg_v = coefficients(-0.3)
    pos_u, pos_v = coefficients(0.3)
    assert neg_u > base_u and neg_v < base_v
    assert pos_u < base_u and pos_v > base_v


def test_energy_identity_holds_for_every_curvature():
    levels = _levels(5)
    q_euc = levels[0] + levels[1] + levels[2]
    for c in ([-0.45] * 4, [-0.1, 0.1, -0.3, 0.3], [0.45] * 4):
        q = GY.compose_levels(levels, torch.tensor(c), cold_curvature=False)["q"]
        assert torch.allclose(q.norm(dim=-1), q_euc.norm(dim=-1), atol=1e-5, rtol=1e-6)


def test_sign_probe_learns_both_curvature_orders():
    levels = _levels(6)
    for target_sign in (-0.3, 0.3):
        with torch.no_grad():
            target = GY.compose_levels(
                levels, torch.full((4,), target_sign), cold_curvature=False)["q"]
        alpha = torch.zeros(4, requires_grad=True)
        opt = torch.optim.Adam([alpha], lr=0.08)
        for _ in range(200):
            c = GY.CMAX_DEFAULT * torch.tanh(alpha)
            loss = (GY.compose_levels(levels, c, cold_curvature=False)["q"]
                    - target).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        learned = (GY.CMAX_DEFAULT * torch.tanh(alpha)).detach()
        assert float(learned.mean()) * target_sign > 0.0
        assert abs(float(learned.mean())) > 0.1


def test_model_gradients_reach_all_parts_and_alpha():
    model = _model(seed=7)
    bank = GY.CurvBank()
    with torch.no_grad():
        bank.alpha.fill_(0.5)
    head = GC.build_readout(32, 32)
    x = torch.randn(32, 64)
    target = torch.randn(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    reconstructed, quant, _, _, quantized = model(
        x, curvatures=bank.curvatures(), cold_curvature=False,
        return_quantized=True)
    loss = (reconstructed.square().mean() + quant
            + GC.graph_coordinate_loss(head, quantized, target, valid))
    loss.backward()
    assert float(model.encoder.mlp[-1].weight.grad.abs().sum()) > 0.0
    assert float(model.decoder.mlp[-1].weight.grad.abs().sum()) > 0.0
    assert float(head.weight.grad.abs().sum()) > 0.0
    assert float(bank.alpha.grad.abs().sum()) > 0.0


def test_checkpoint_reload_reproduces_the_composed_output():
    model = _model(seed=8)
    x = torch.randn(48, 64)
    c = torch.tensor([0.3, -0.2, 0.15, -0.1])
    with torch.no_grad():
        model.saved_curvatures.copy_(c)
        reference = model(x, curvatures=c, cold_curvature=False)[0]
    payload = {name: value.detach().clone() for name, value in model.state_dict().items()}
    reloaded = _model(seed=9)
    reloaded.load_state_dict(payload, strict=False)
    with torch.no_grad():
        got = reloaded(x, curvatures=c, cold_curvature=False)[0]
    assert torch.equal(reference, got)
