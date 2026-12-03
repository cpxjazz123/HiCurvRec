"""Issue #522 mechanism-spec tests: L3 derivative, per-sample gradients, mutations."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import ricci as RC  # noqa: E402
import train_rqvae as T  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config(dim=32):
    return SimpleNamespace(
        hidden_sizes=(8,), codebook_dim=dim, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def test_l3_gradient_is_exactly_w_at_zero_l3_curvature():
    torch.manual_seed(53)
    layer = RC.HierGyroLinear(16, 5).double()
    z12 = torch.randn(2, 16, dtype=torch.double)
    z12 = 1.5 * z12 / z12.norm(dim=-1, keepdim=True)
    q3 = torch.randn(2, 16, dtype=torch.double, requires_grad=True)
    c12 = torch.full((2, 4), -0.45, dtype=torch.double)
    jac = torch.autograd.functional.jacobian(
        lambda value: layer(z12, value, c12, torch.zeros(4, dtype=torch.double),
                            cold_curvature=False),
        q3, vectorize=True)
    for sample in range(2):
        block = jac[sample, :, sample, :]
        assert torch.allclose(block, layer.weight, atol=1e-9, rtol=0)


def test_per_sample_curvature_gradcheck():
    torch.manual_seed(59)
    layer = RC.HierGyroLinear(8, 2).double()
    z12 = torch.randn(2, 8, dtype=torch.double) * 0.2
    q3 = torch.randn(2, 8, dtype=torch.double) * 0.2
    c12 = (torch.rand(2, 4, dtype=torch.double) - 0.5) * 0.4
    c12.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: layer(a, b, c, torch.zeros(4, dtype=torch.double),
                              cold_curvature=False),
        (z12, q3, c12), atol=1e-4, rtol=1e-3)


def test_dual_end_drives_every_field_parameter_and_the_encoder():
    torch.manual_seed(61)
    model = RQVAE(_config(), in_dim=32)
    field = RC.HierCurvField()
    field.alpha0.data.normal_(0, 0.2)
    field.w_kappa.data.normal_(0, 0.05)
    field.alpha3.data.normal_(0, 0.2)
    embeddings = torch.randn(16, 32)
    reconstructed, quant, _, _, quantized, z12, q3, c12, c3 = model(
        embeddings, return_quantized=True, return_parts=True,
        cold_curvature=False, field=field)
    loss, _ = model.compute_loss(embeddings, reconstructed, quant)
    target = torch.zeros(16, 32)
    valid = torch.ones(16, dtype=torch.bool)
    head = RC.HierGyroLinear(32, 32)
    aux = RC.hier_graph_loss(head, z12, q3, target, valid, c12, c3,
                             cold_curvature=False, weight=0.02)
    (loss + aux).backward()
    for name in ("alpha0", "w_kappa", "alpha3"):
        grad = getattr(field, name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    encoder_linear = next(m for m in model.encoder.modules() if isinstance(m, nn.Linear))
    assert encoder_linear.weight.grad.abs().sum() > 0
    assert float(T.FIELD_LR_FACTOR) == 5.0
    source = (TREE / "train_rqvae.py").read_text()
    assert '"weight_decay": 0.0' in source


def test_mutation_a_freezing_the_field_changes_the_readout():
    torch.manual_seed(67)
    layer = RC.HierGyroLinear(16, 8)
    z12 = torch.randn(4, 16)
    q3 = torch.randn(4, 16)
    warm = layer(z12, q3, torch.full((4, 4), 0.25), torch.full((4,), -0.2),
                 cold_curvature=False)
    frozen = layer(z12, q3, torch.zeros(4, 4), torch.zeros(4), cold_curvature=False)
    assert not torch.allclose(warm, frozen)


def test_mutation_c_merging_q3_into_the_prefix_changes_the_readout():
    torch.manual_seed(71)
    layer = RC.HierGyroLinear(16, 8)
    z12 = torch.randn(3, 16)
    q3 = torch.randn(3, 16)
    c12 = torch.full((3, 4), 0.2)
    decoupled = layer(z12, q3, c12, torch.zeros(4), cold_curvature=False)
    merged = layer(z12 + q3, torch.zeros_like(q3), c12, torch.zeros(4),
                   cold_curvature=False)
    assert not torch.allclose(decoupled, merged)


def test_mutation_d_missing_triangle_term_changes_the_ricci_target():
    rows = [0, 1, 1, 2, 0, 2]
    cols = [1, 0, 2, 1, 2, 0]
    clique = sparse.csr_matrix((np.ones(6), (rows, cols)), shape=(3, 3))
    stat = RC.forman_ricci(clique, np.arange(3))
    tri = (clique > 0).astype(float) @ (clique > 0).astype(float)
    degree = np.asarray((clique > 0).sum(1)).ravel()
    broken = (4.0 - degree[0] - degree[1]) / (degree[0] + degree[1])
    assert tri[0, 1] == 1.0
    assert np.isclose(stat["kappa_raw"][0], 0.75)
    assert not np.isclose(stat["kappa_raw"][0], broken)


def test_decoder_init_matches_the_euclidean_linear_under_the_same_seed():
    torch.manual_seed(73)
    linear = nn.Linear(32, 128)
    torch.manual_seed(73)
    hier = RC.HierGyroLinear(32, 128)
    assert torch.equal(linear.weight, hier.weight)
    assert torch.equal(linear.bias, hier.bias)
    torch.manual_seed(79)
    nn.init.xavier_normal_(linear.weight)
    nn.init.zeros_(linear.bias)
    torch.manual_seed(79)
    nn.init.xavier_normal_(hier.weight)
    nn.init.zeros_(hier.bias)
    assert torch.equal(linear.weight, hier.weight)
    assert torch.equal(hier.bias, torch.zeros_like(hier.bias))


def test_warm_multi_batch_updates_the_field():
    torch.manual_seed(83)
    model = RQVAE(_config(), in_dim=32)
    field = RC.HierCurvField()
    head = RC.HierGyroLinear(32, 32)
    optimizer = torch.optim.AdamW([
        {"params": list(model.parameters()) + list(head.parameters()), "lr": 1e-3},
        {"params": list(field.parameters()), "lr": 5e-3, "weight_decay": 0.0},
    ])
    before = field.w_kappa.detach().clone()
    for _ in range(2):
        embeddings = torch.randn(8, 32)
        reconstructed, quant, _, _, _, z12, q3, c12, c3 = model(
            embeddings, return_quantized=True, return_parts=True,
            cold_curvature=False, field=field)
        loss, _ = model.compute_loss(embeddings, reconstructed, quant)
        aux = RC.hier_graph_loss(head, z12, q3, torch.zeros(8, 32),
                                 torch.ones(8, dtype=torch.bool), c12, c3,
                                 cold_curvature=False, weight=0.02)
        total = loss + aux
        assert torch.isfinite(total)
        total.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    assert not torch.equal(before, field.w_kappa.detach())
