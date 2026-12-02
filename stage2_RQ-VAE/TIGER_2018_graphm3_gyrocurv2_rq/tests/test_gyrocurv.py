"""Issue #517: monotone signed Gyro-Linear, RNG alignment, gradients, safety."""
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


def _pair(seed=0, dim=32, sk=(-1.0, -1)):
    torch.manual_seed(seed)
    cfg = _cfg(dim=dim, sk=sk)
    cand = RQVAE(cfg, in_dim=8)
    plain = Plain(cfg, in_dim=8)
    plain.encoder.load_state_dict(cand.encoder.state_dict())
    plain.rq.load_state_dict(cand.rq.state_dict())
    gyro_linears = [cand.decoder.first] + [m for m in cand.decoder.rest.mlp
                                           if isinstance(m, nn.Linear)]
    plain_linears = [m for m in plain.decoder.mlp if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for source, target in zip(gyro_linears, plain_linears):
            target.weight.copy_(source.weight)
            target.bias.copy_(source.bias)
    return cand, plain


def test_rng_stream_matches_graphm3_after_xavier_init():
    import train_rqvae as trainer
    torch.manual_seed(42)
    cand = RQVAE(_cfg(dim=32, sk=(-1.0, -1)), in_dim=8)
    construction_state = torch.get_rng_state().clone()
    torch.manual_seed(42)
    plain = Plain(_cfg(dim=32, sk=(-1.0, -1)), in_dim=8)
    assert torch.equal(construction_state, torch.get_rng_state()), (
        "model construction consumed a different number of RNG draws")
    torch.manual_seed(7)
    trainer.initialize_tiger_weights(cand)
    torch.manual_seed(7)
    trainer.initialize_tiger_weights(plain)
    cand_state = {k: v for k, v in cand.state_dict().items() if not k.startswith("decoder.")}
    plain_state = {k: v for k, v in plain.state_dict().items() if not k.startswith("decoder.")}
    for name, value in cand_state.items():
        assert torch.equal(value, plain_state[name]), name
    gyro_linears = [cand.decoder.first] + [m for m in cand.decoder.rest.mlp
                                           if isinstance(m, nn.Linear)]
    plain_linears = [m for m in plain.decoder.mlp if isinstance(m, nn.Linear)]
    for layer, target in zip(gyro_linears, plain_linears):
        assert torch.equal(layer.weight, target.weight)
        assert torch.equal(layer.bias, target.bias)


def test_cold_stack_is_bitwise_the_graphm3_stack():
    cand, plain = _pair(2, dim=32)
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
        if name.startswith("decoder.mlp."):
            continue
        assert torch.equal(grads[name], parameter.grad), name
    gyro_linears = [cand.decoder.first] + [m for m in cand.decoder.rest.mlp
                                           if isinstance(m, nn.Linear)]
    plain_linears = [m for m in plain.decoder.mlp if isinstance(m, nn.Linear)]
    for layer, target_layer in zip(gyro_linears, plain_linears):
        prefix = next(n for n, p in cand.named_parameters() if p is layer.weight)
        assert torch.equal(grads[prefix], target_layer.weight.grad)


def test_branches_continuous_and_taylor_derivative():
    torch.manual_seed(3)
    z_bar = torch.randn(1, 8, dtype=torch.float64)
    w = torch.randn(5, 8, dtype=torch.float64)
    w = w / w.norm(dim=-1, keepdim=True)

    def value(c):
        return GY.signed_geodesic(z_bar, w, torch.tensor(c, dtype=torch.float64))

    for c in (-0.4, -1e-5, 0.0, 1e-5, 0.4):
        assert torch.isfinite(value(c)).all()
    assert torch.allclose(value(1e-5), value(0.0), atol=5e-5, rtol=0.0)
    assert torch.allclose(value(-1e-5), value(0.0), atol=5e-5, rtol=0.0)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    distance = GY.signed_geodesic(z_bar, w, c)
    distance.sum().backward()
    radius = float(z_bar.norm())
    mu = (z_bar[0] @ w.t()) / (radius * w.norm(dim=-1))
    analytic = float((-(1.0 / 6.0) * radius ** 3 * mu * (1.0 - mu * mu)).sum())
    assert abs(float(c.grad) - analytic) < 1e-8


def test_hyperbolic_large_u_identity_is_continuous():
    torch.manual_seed(4)
    z = torch.randn(1, 8, dtype=torch.float64)
    w = torch.randn(4, 8, dtype=torch.float64)
    w = w / w.norm(dim=-1, keepdim=True)
    # u = s*r ~ 15 around c=-0.49 (r ~ 1.9): pick c to hit the boundary.
    for c_value in (-0.49, -0.3, -0.1):
        c = torch.tensor(c_value, dtype=torch.float64)
        s = float(torch.sqrt(torch.abs(c)))
        u = s * float(z.norm())
        moved = torch.tensor(c_value + (0 if u <= 15 else -1e-4), dtype=torch.float64)
        a = GY.signed_geodesic(z, w, c)
        b = GY.signed_geodesic(z, w, moved)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert torch.allclose(a, b, atol=1e-3, rtol=0.0)
    # explicit identity check against the small-u formula
    z_big = torch.randn(1, 8, dtype=torch.float64)
    z_big = z_big * (30.0 / float(z_big.norm()))
    c = torch.tensor(-0.49, dtype=torch.float64)
    s = float(torch.sqrt(torch.abs(c)))
    u = s * float(z_big.norm())
    assert u > 15
    actual = GY.signed_geodesic(z_big, w, c)
    t = float(torch.exp(torch.tensor(-2.0 * u)))
    mu = (z_big[0] @ w.t()) / (float(z_big.norm()) * w.norm(dim=-1))
    mu = mu.clamp(-1 + 1e-6, 1 - 1e-6)
    root = torch.sqrt(mu * mu * (1 - t) ** 2 + 4 * t)
    expected = torch.sign(mu) * (u + torch.log((mu.abs() * (1 - t) + root) / 2)) / s
    assert torch.allclose(actual, expected, atol=1e-10)


def test_heavy_tails_and_singularities_stay_finite():
    torch.manual_seed(5)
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
    for c in (0.49, 0.3):
        s = torch.sqrt(torch.tensor(c))
        for radius in (0.0, 0.17, 1.6, 100.0, 1e5):
            r_eff = GY.spherical_radius(torch.tensor(radius), s)
            assert float(s * r_eff) < 1.35 + 1e-6
    for c in (-0.49, -0.3):
        s = torch.sqrt(torch.tensor(-c))
        for radius in (0.17, 1.6, 100.0):
            d = GY.signed_geodesic(torch.tensor([[radius] + [0.0] * 7]),
                                   torch.tensor([[1.0] + [0.0] * 7]), torch.tensor(c))
            assert abs(float(d)) > abs(float(radius)) * 0.99


def test_distance_is_strictly_monotone_over_the_curvature_range():
    torch.manual_seed(6)
    z = torch.randn(1, 8, dtype=torch.float64)
    w = torch.randn(3, 8, dtype=torch.float64)
    w = w / w.norm(dim=-1, keepdim=True)
    grid = torch.linspace(-0.45, 0.45, 181, dtype=torch.float64)
    values = torch.stack([GY.signed_geodesic(z, w, c) for c in grid])
    diffs = values[1:] - values[:-1]
    mu = (z[0] @ w.t()) / (float(z.norm()) * w.norm(dim=-1))
    signed = diffs * torch.sign(mu).unsqueeze(0)
    assert (signed <= 1e-12).all(), float(signed.max())
    # Large-radius rows exercise the spherical quartic: without it, sin(s r)
    # oscillates and d(c) is not monotone.
    z_big = torch.randn(1, 8, dtype=torch.float64)
    z_big = z_big * (30.0 / float(z_big.norm()))
    values = torch.stack([GY.signed_geodesic(z_big, w, c) for c in grid])
    diffs = values[1:] - values[:-1]
    mu = (z_big[0] @ w.t()) / (float(z_big.norm()) * w.norm(dim=-1))
    signed = diffs * torch.sign(mu).unsqueeze(0)
    assert (signed <= 1e-12).all(), float(signed.max())


def _fit_curvature(target_curvature, seed, steps=400, lr=0.05):
    torch.manual_seed(seed)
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


def test_sign_recovery_is_20_of_20():
    wins = 0
    for seed in range(20):
        negative, _, _ = _fit_curvature(-0.3, seed)
        positive, _, _ = _fit_curvature(0.3, seed)
        if float(negative.mean()) < -0.15 and float(positive.mean()) > 0.15:
            wins += 1
    assert wins == 20, wins


def _trainer_groups(model, head, bank):
    return [
        {"params": list(model.parameters()) + list(head.parameters()),
         "lr": 1e-3, "weight_decay": 1e-4},
        {"params": list(bank.parameters()), "lr": 5e-3, "weight_decay": 0.0},
    ]


def test_curvature_group_and_both_ends_drive_alpha():
    torch.manual_seed(7)
    model = RQVAE(_cfg(dim=32, sk=(-1.0, -1)), in_dim=8)
    head = GY.GyroLinear(32, 32)
    bank = GY.CurvBank()
    groups = _trainer_groups(model, head, bank)
    assert groups[1]["weight_decay"] == 0.0 and groups[1]["lr"] == 5.0 * groups[0]["lr"]
    x = torch.randn(32, 8)
    c = bank.curvatures()
    reconstructed, quant, _, _, zhat = model(x, return_quantized=True, curvatures=c,
                                             cold_curvature=False)
    reconstructed.square().mean().backward(retain_graph=True)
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
    cold_loss = model(x, curvatures=bank2.zero(), cold_curvature=True)[0].square().mean()
    cold_loss.backward()
    assert bank2.alpha.grad is None or float(bank2.alpha.grad.abs().sum()) == 0.0


def test_two_consecutive_warm_batches_with_rebuilt_curvature():
    torch.manual_seed(8)
    model = RQVAE(_cfg(dim=32, sk=(-1.0, -1)), in_dim=8)
    head = GY.GyroLinear(32, 32)
    bank = GY.CurvBank()
    optimizer = torch.optim.AdamW(_trainer_groups(model, head, bank))
    for _ in range(2):
        x = torch.randn(16, 8)
        c = bank.curvatures()
        reconstructed, quant, _, _, _ = model(x, return_quantized=True, curvatures=c,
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


def test_frozen_mechanism_constants_are_the_contract_values():
    assert GY.BETA == 1.35
    assert GY.EPS0 == 1e-5
    assert GY.SPLIT_U == 15.0
    assert GY.CMAX_DEFAULT == 0.5 and GY.TAU_DEFAULT == 0.2
