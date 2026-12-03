"""Issue #505: curvature RQ equivalence, gradients and curvature adaptation."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm3_curv as GM3  # noqa: E402
from curvature import CurvatureBank, dist_c, exp0, geodesic_sq, pair_scale_ratio  # noqa: E402
from model.curvq import CurvRQLayer, CurvVQLayer  # noqa: E402
from model import RQVAE  # noqa: E402
from model.layers import RQLayer, VQLayer  # noqa: E402


def _cfg(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_single_level_is_componentwise_equal_to_euclidean_at_zero_curvature():
    torch.manual_seed(0)
    dim = 8
    plain = VQLayer(16, dim, beta=0.25)
    bank = CurvatureBank(1)
    curved = CurvVQLayer(16, dim, 0.25, -1.0, -1, bank, 0)
    curved.embed.weight.data.copy_(plain.embed.weight.data)
    plain = plain.double(); curved = curved.double()
    x = torch.randn(12, dim, dtype=torch.float64)
    q_plain, loss_plain, _, idx_plain = plain(x)
    q_curv, loss_curv, _, idx_curv = curved(x)
    assert torch.equal(idx_plain, idx_curv)
    assert torch.allclose(q_plain, q_curv, atol=1e-7)
    assert torch.allclose(loss_plain, loss_curv, atol=1e-7)


def test_residual_stack_is_componentwise_equal_to_euclidean_at_zero_curvature():
    torch.manual_seed(1)
    cfg = _cfg()
    plain = RQLayer(cfg)
    curved = CurvRQLayer(cfg)
    for a, b in zip(plain.vq_layers, curved.vq_layers):
        b.embed.weight.data.copy_(a.embed.weight.data)
    plain = plain.double(); curved = curved.double()
    x = torch.randn(24, cfg.codebook_dim, dtype=torch.float64)
    q_plain, loss_plain, _, tok_plain = plain(x)
    q_curv, loss_curv, _, tok_curv = curved(x)
    assert torch.equal(tok_plain, tok_curv)
    assert torch.allclose(q_plain, q_curv, atol=1e-7)
    assert torch.allclose(loss_plain, loss_curv, atol=1e-7)


def test_readout_loss_equals_euclidean_huber_at_zero_curvature():
    torch.manual_seed(2)
    head = GC.build_readout(8, 32)
    bank = CurvatureBank(3)
    quantized = torch.randn(16, 8)
    target = torch.randn(16, 32)
    valid = torch.ones(16, dtype=torch.bool)
    valid[3] = False
    euclid = GC.graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    curved = GM3.graph_curv_loss(head, quantized, target, valid, bank, weight=1.0)
    assert torch.allclose(euclid, curved, atol=1e-7)


def test_encoder_codebook_head_and_curvature_all_receive_gradient():
    torch.manual_seed(3)
    cfg = _cfg()
    model = RQVAE(cfg, in_dim=8)
    head = GC.build_readout(8, 32)
    x = torch.randn(32, 8)
    _, quant, _, _, quantized = model(x, return_quantized=True)
    loss = quant + GM3.graph_curv_loss(head, quantized, torch.randn(32, 32),
                                      torch.ones(32, dtype=torch.bool),
                                      model.rq.bank, weight=1.0)
    loss.backward()
    grads = {name: float(p.grad.abs().sum()) for name, p in model.named_parameters() if p.grad is not None}
    assert any(name.startswith("encoder") and value > 0 for name, value in grads.items())
    assert any("embed" in name and value > 0 for name, value in grads.items())
    assert all(torch.isfinite(model.rq.bank.alpha.grad))
    assert bool(torch.isfinite(model.rq.bank.alpha_graph.grad)) and float(model.rq.bank.alpha_graph.grad.abs()) > 0


def _tree_distances(n: int = 16, seed: int = 7, lo: float = 0.2, hi: float = 2.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    edges = [(i, int(torch.randint(0, i, (1,), generator=generator))) for i in range(1, n)]
    dist = torch.full((n, n), 1e6)
    for i in range(n):
        dist[i, i] = 0.0
    for a, b in edges:
        dist[a, b] = dist[b, a] = float(torch.rand((), generator=generator) * (hi - lo) + lo)
    for k in range(n):
        dist = torch.minimum(dist, dist[:, k, None] + dist[None, k, :])
    return dist


def _classical_mds(dist: torch.Tensor, dim: int = 4) -> torch.Tensor:
    n = dist.shape[0]
    centering = torch.eye(n) - torch.ones(n, n) / n
    gram = -0.5 * centering @ (dist ** 2) @ centering
    values, vectors = torch.linalg.eigh(gram)
    return vectors[:, -dim:] * values[-dim:].clamp_min(0).sqrt()


def _sphere(dist_seed: int = 8, n: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(dist_seed)
    points = torch.randn(n, 3, generator=generator)
    points = points / points.norm(dim=-1, keepdim=True)
    return points, torch.arccos((points @ points.t()).clamp(-1.0, 1.0))


def _fit_curvature(points: torch.Tensor, target: torch.Tensor, steps: int = 400) -> float:
    alpha = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=0.05)
    n = points.shape[0]
    i, j = torch.triu_indices(n, n, offset=1)
    for _ in range(steps):
        c = 0.25 * torch.tanh(alpha)
        mapped = exp0(points, c)
        rho = pair_scale_ratio(points, c)
        pred = dist_c(mapped[i], mapped[j], c) / rho
        loss = ((pred - target[i, j]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(0.25 * torch.tanh(alpha.detach()))


def test_scale_corrected_geometry_adapts_curvature_by_structure():
    tree = _tree_distances()
    c_tree = _fit_curvature(_classical_mds(tree), tree)
    points, sphere = _sphere()
    c_sphere = _fit_curvature(points, sphere)
    assert c_tree < 0.0, c_tree
    assert c_sphere > 0.0, c_sphere


def test_code_selection_uses_the_geodesic_metric_not_euclidean():
    torch.manual_seed(6)
    bank = CurvatureBank(1)
    with torch.no_grad():
        bank.alpha[0] = torch.atanh(torch.tensor(0.2 / bank.cmax))
    layer = CurvVQLayer(16, 8, 0.25, -1.0, -1, bank, 0)
    x = torch.randn(20, 8) * 0.3
    c = bank.c()[0]
    p = exp0(x, c)
    q = exp0(layer.get_code_embs(), c)
    geo = dist_c(p[:, None, :], q[None, :, :], c).pow(2)
    expected = torch.argmin(geo, dim=-1)
    assert torch.allclose(geo, geodesic_sq(p, q, c), atol=1e-6)
    _, _, _, idx = layer(x)
    assert torch.equal(idx.view(-1), expected)
    euclid = (x.pow(2).sum(1, keepdim=True) - 2 * x @ layer.get_code_embs().t()
              + layer.get_code_embs().pow(2).sum(1, keepdim=True).t())
    assert not torch.allclose(geo, euclid, atol=1e-3)


def test_every_parameter_participates_in_the_cold_ramp_backward():
    # Regression for the DDP failure "Expected to have finished reduction":
    # while the motif weight is 0 the readout curvature is otherwise unused,
    # so the training step must keep it in the autograd graph.
    torch.manual_seed(9)
    cfg = _cfg()
    model = RQVAE(cfg, in_dim=8)
    x = torch.randn(16, 8)
    reconstructed, quant, _, _ = model(x)
    total = reconstructed.square().mean() + quant + 0.0 * model.rq.bank.c_graph()
    total.backward()
    assert all(p.grad is not None for p in model.parameters())
