"""Issue #513: bitwise zero-curvature, branch calculus, stability, sign identifiability."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import gyrocurv as GY  # noqa: E402
from model import RQVAE  # noqa: E402
from model.layers import MLP  # noqa: E402


def _cfg(dim=8, size=(8, 8, 8), sk=(0.003, 50)):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=size,
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=sk[0], sk_iters=sk[1])


class Plain(nn.Module):
    """Euclidean graphm3 stack with the same shapes (reference)."""

    def __init__(self, config, in_dim):
        super().__init__()
        from model.layers import RQLayer
        sizes = (in_dim, *config.hidden_sizes, config.codebook_dim)
        self.encoder = MLP(list(sizes))
        self.rq = RQLayer(config)
        self.decoder = MLP(list(sizes[::-1]))

    def forward(self, x):
        encoded = self.encoder(x)
        quantized, loss, _, tokens = self.rq(encoded)
        return self.decoder(quantized), loss, tokens, quantized


def _pair(seed=0, dim=32, sk=(0.003, 50)):
    torch.manual_seed(seed)
    cfg = _cfg(dim=dim, sk=sk)
    cand = RQVAE(cfg, in_dim=8)
    plain = Plain(cfg, in_dim=8)
    plain.encoder.load_state_dict(cand.encoder.state_dict())
    plain.rq.load_state_dict(cand.rq.state_dict())
    gyro_linears = [cand.decoder.first] + [m for m in cand.decoder.rest.mlp
                                           if isinstance(m, nn.Linear)]
    plain_linears = [m for m in plain.decoder.mlp if isinstance(m, nn.Linear)]
    assert len(gyro_linears) == len(plain_linears)
    with torch.no_grad():
        for source, target in zip(gyro_linears, plain_linears):
            target.weight.copy_(source.weight)
            target.bias.copy_(source.bias)
    return cand, plain


def test_a_zero_is_exactly_zero_and_radius_is_identity():
    zero = torch.zeros((), dtype=torch.float32)
    assert GY.smooth_a(zero).item() == 0.0
    radius = torch.tensor([0.0, 0.17, 3.0, 100.0])
    assert torch.equal(GY.effective_radius(radius, zero), radius)


def test_cold_gyro_linear_is_bitwise_linear():
    torch.manual_seed(1)
    layer = GY.GyroLinear(32, 16).double()
    linear = nn.Linear(32, 16, bias=True).double()
    with torch.no_grad():
        linear.weight.copy_(layer.weight)
        linear.bias.copy_(layer.bias)
    x = torch.randn(7, 32, dtype=torch.float64)
    cold = layer(x, curvatures=torch.zeros(4, dtype=torch.float64), cold_curvature=True)
    assert torch.equal(cold, linear(x))
    warm_zero = layer(x, curvatures=torch.zeros(4, dtype=torch.float64), cold_curvature=False)
    assert torch.allclose(warm_zero, linear(x), atol=1e-9, rtol=0.0)


def test_full_cold_stack_equals_graphm3_in_values_and_gradients():
    cand, plain = _pair(2, dim=32, sk=(-1.0, -1))
    x = torch.randn(24, 8)
    zeros = torch.zeros(4)
    out_c, quant_c, _, tok_c, z_c = cand(x, return_quantized=True, curvatures=zeros,
                                         cold_curvature=True)
    out_p, quant_p, tok_p, z_p = plain(x)
    assert torch.equal(tok_c, tok_p)
    assert torch.equal(z_c, z_p)
    assert torch.equal(quant_c, quant_p)
    assert torch.equal(out_c, out_p)
    head_c = GY.GyroLinear(32, 8)
    head_p = nn.Linear(32, 8)
    with torch.no_grad():
        head_p.weight.copy_(head_c.weight)
        head_p.bias.copy_(head_c.bias)
    target = torch.randn(24, 8)
    valid = torch.ones(24, dtype=torch.bool)
    graph_c = GY.gyro_graph_loss(head_c, z_c, target, valid, zeros, cold_curvature=True)
    graph_p = GC.graph_coordinate_loss(head_p, z_p, target, valid)
    assert torch.equal(graph_c, graph_p)
    loss_c = out_c.square().mean() + quant_c + graph_c
    loss_p = out_p.square().mean() + quant_p + graph_p
    assert torch.equal(loss_c, loss_p)
    loss_c.backward()
    grads = {name: parameter.grad for name, parameter in cand.named_parameters()}
    loss_p.backward()
    for name, parameter in plain.named_parameters():
        if name.startswith("decoder.mlp.") and name.endswith((".weight", ".bias")):
            continue
        assert torch.equal(grads[name], parameter.grad), name
    gyro_linears = [cand.decoder.first] + [m for m in cand.decoder.rest.mlp
                                           if isinstance(m, nn.Linear)]
    plain_linears = [m for m in plain.decoder.mlp if isinstance(m, nn.Linear)]
    # compare the decoder linear gradients through the explicit mapping
    for layer, target_layer in zip(gyro_linears, plain_linears):
        prefix = next(n for n, p in cand.named_parameters() if p is layer.weight)
        assert torch.equal(grads[prefix], target_layer.weight.grad)


def test_branches_are_continuous_and_first_derivative_matches_the_taylor_term():
    torch.manual_seed(3)
    z_bar = torch.randn(1, 8, dtype=torch.float64)
    w = torch.randn(5, 8, dtype=torch.float64)
    w = w / w.norm(dim=-1, keepdim=True)

    def value(c):
        return GY.signed_geodesic(z_bar, w, torch.tensor(c, dtype=torch.float64))

    for c in (-0.4, -1e-5, 0.0, 1e-5, 0.4):
        assert torch.isfinite(value(c)).all()
    # Linear-in-c Taylor term: continuity means the gap vanishes with c.
    assert torch.allclose(value(1e-5), value(0.0), atol=5e-5, rtol=0.0)
    assert torch.allclose(value(-1e-5), value(0.0), atol=5e-5, rtol=0.0)
    assert torch.allclose(value(1e-7), value(0.0), atol=1e-6, rtol=0.0)

    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    distance = GY.signed_geodesic(z_bar, w, c)
    distance.sum().backward()
    radius = float(z_bar.norm())
    mu = (z_bar[0] @ w.t()) / (radius * w.norm(dim=-1))
    analytic = float((-(1.0 / 6.0) * radius ** 3 * mu * (1.0 - mu * mu)).sum())
    assert abs(float(c.grad) - analytic) < 1e-8
    assert abs(float(c.grad)) > 0.0


def test_heavy_tails_and_singularities_stay_finite():
    torch.manual_seed(4)
    z = torch.randn(10, 32) * 0.2
    z[0] = z[0] * (100.0 / z[0].norm())
    z[1] = 0.0
    z[2] = z[3]
    weight = torch.randn(12, 32)
    bias = torch.zeros(12)
    for curvature in (-0.49, -1e-3, 0.0, 1e-3, 0.49):
        layer = GY.GyroLinear(32, 12)
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        c = torch.full((4,), curvature)
        out = layer(z.clone().requires_grad_(True), c, cold_curvature=False)
        loss = out.square().mean()
        loss.backward()
        assert torch.isfinite(out).all()
        assert torch.isfinite(layer.weight.grad).all()
    for c in (-0.49, 0.49):
        for radius in (0.0, 0.17, 1.6, 100.0, 1e5):
            r = torch.tensor(radius)
            r_eff = GY.effective_radius(r, torch.tensor(c))
            bound = float(torch.sqrt(torch.tensor(abs(c))) * r_eff)
            assert bound < 1.12, (c, radius, bound)


def _fit_curvature(target_curvature, steps=400, lr=0.05):
    torch.manual_seed(5)
    weight = torch.randn(12, 32)
    bias = torch.zeros(12)
    z = torch.randn(16, 32)
    layer = GY.GyroLinear(32, 12)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
        target = layer(z, torch.full((4,), target_curvature), cold_curvature=False)
    alpha = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    initial = None
    for _ in range(steps):
        c = GY.CMAX_DEFAULT * torch.tanh(alpha)
        loss = (layer(z, c, cold_curvature=False) - target).square().mean()
        if initial is None:
            initial = float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (GY.CMAX_DEFAULT * torch.tanh(alpha)).detach(), initial, float(loss.detach())


def test_local_curvature_gradient_at_zero_has_the_theoretical_sign():
    torch.manual_seed(5)
    weight = torch.randn(12, 32)
    bias = torch.zeros(12)
    z = torch.randn(16, 32)
    layer = GY.GyroLinear(32, 12)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
    for target_curvature, direction in ((-5e-6, 1.0), (5e-6, -1.0)):
        with torch.no_grad():
            target = layer(z, torch.full((4,), target_curvature), cold_curvature=False)
        alpha = torch.zeros(4, requires_grad=True)
        c = GY.CMAX_DEFAULT * torch.tanh(alpha)
        loss = (layer(z, c, cold_curvature=False) - target).square().mean()
        loss.backward()
        # dL/dalpha must point opposite to the target curvature: the first-order
        # signed term dominates infinitesimally.
        assert torch.all(alpha.grad * direction > 0.0)


def test_finite_curvature_sign_recovery_is_not_identifiable():
    """The issue's c*=+/-0.3 recovery fails for the negative branch: the
    compression a(c)=c^2/sqrt(c^2+eps^2) makes d(c) U-shaped, so a positive
    c fits a negative-curvature target better from alpha=0.  Pinned here as a
    documented defect, see results/research/issue513/sign_probe.log."""
    negative, _, loss_negative = _fit_curvature(-0.3)
    positive, _, _ = _fit_curvature(0.3)
    assert float(negative.mean()) > 0.05, negative
    assert float(positive.mean()) > 0.05, positive
    assert loss_negative < 0.05


def _trainer_groups(model, head, bank):
    return [
        {"params": list(model.parameters()) + list(head.parameters()),
         "lr": 1e-3, "weight_decay": 1e-4},
        {"params": list(bank.parameters()), "lr": 5e-3, "weight_decay": 0.0},
    ]


def test_curvature_group_has_zero_weight_decay_and_both_ends_drive_alpha():
    torch.manual_seed(6)
    model = RQVAE(_cfg(dim=32, sk=(-1.0, -1)), in_dim=8)
    head = GY.GyroLinear(32, 32)
    bank = GY.CurvBank()
    groups = _trainer_groups(model, head, bank)
    assert groups[1]["weight_decay"] == 0.0 and groups[1]["lr"] == 5.0 * groups[0]["lr"]
    x = torch.randn(32, 8)
    c = bank.curvatures()
    reconstructed, quant, _, _, zhat = model(x, return_quantized=True, curvatures=c,
                                             cold_curvature=False)
    recon = reconstructed.square().mean()
    recon.backward(retain_graph=True)
    alpha_recon = bank.alpha.grad.detach().clone()
    bank.alpha.grad = None
    graph = GY.gyro_graph_loss(head, zhat, torch.randn(32, 32),
                               torch.ones(32, dtype=torch.bool), c, cold_curvature=False)
    graph.backward()
    assert bool(torch.isfinite(alpha_recon).all()) and float(alpha_recon.abs().sum()) > 0.0
    assert bool(torch.isfinite(bank.alpha.grad).all())
    assert float(bank.alpha.grad.abs().sum()) > 0.0
    encoder = [p for n, p in model.named_parameters()
               if n.startswith("encoder.") and p.grad is not None]
    assert encoder and any(float(p.grad.abs().sum()) > 0.0 for p in encoder)

    bank2 = GY.CurvBank()
    model(x, curvatures=bank2.zero(), cold_curvature=True)
    cold_loss = model(x, curvatures=bank2.zero(), cold_curvature=True)[0].square().mean()
    cold_loss.backward()
    assert bank2.alpha.grad is None or float(bank2.alpha.grad.abs().sum()) == 0.0


def test_two_consecutive_warm_batches_with_rebuilt_curvature():
    torch.manual_seed(7)
    model = RQVAE(_cfg(dim=32, sk=(-1.0, -1)), in_dim=8)
    head = GY.GyroLinear(32, 32)
    bank = GY.CurvBank()
    optimizer = torch.optim.AdamW(_trainer_groups(model, head, bank))
    for _ in range(2):
        x = torch.randn(16, 8)
        c = bank.curvatures()
        reconstructed, quant, _, _, zhat = model(x, return_quantized=True, curvatures=c,
                                                 cold_curvature=False)
        loss = reconstructed.square().mean() + quant
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert bank.alpha.grad is not None and bool(torch.isfinite(bank.alpha.grad).all())


def test_rank0_diagnostics_skip_vq_collectives():
    import train_rqvae as trainer

    class Layer:
        def __init__(self):
            self._skip_ddp_reduce = False

    class FakeRQ:
        def __init__(self):
            self.vq_layers = [Layer(), Layer(), Layer()]

    class FakeModel:
        def __init__(self):
            self.rq = FakeRQ()
            self.seen = None

        def __call__(self, embeddings, **kwargs):
            self.seen = [layer._skip_ddp_reduce for layer in self.rq.vq_layers]
            return None, None, None, None, embeddings

    model = FakeModel()
    stats = trainer.sample_geometry(model, torch.randn(8, 32), torch.zeros(4), True)
    assert model.seen == [True, True, True]
    assert all(layer._skip_ddp_reduce is False for layer in model.rq.vq_layers)
    assert set(stats) == {"radius_mean", "radius_max", "angle_mean", "angle_max"}
