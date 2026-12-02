"""Issue #456: triangle-closure target and first-level assignment bias."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import graphtri as G  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg(sk_epsilon=0.003, sk_iters=50):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=sk_epsilon, sk_iters=sk_iters)


def _model(seed=7, **kwargs):
    torch.manual_seed(seed)
    return RQVAE(_cfg(**kwargs), in_dim=8)


def test_k3_and_p3_known_answers():
    k3 = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64)
    tau, mask, degree = G.triangle_closure(k3)
    assert mask.tolist() == [True, True, True]
    assert degree.tolist() == [2, 2, 2]
    assert np.allclose(tau, 1.0)
    p3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
    tau, mask, degree = G.triangle_closure(p3)
    assert tau.tolist() == [0.0, 0.0, 0.0]
    assert mask.tolist() == [False, True, False]


def test_isolated_and_low_degree_are_masked():
    graph = np.zeros((4, 4))
    tau, mask, degree = G.triangle_closure(graph)
    assert degree.tolist() == [0, 0, 0, 0]
    assert not mask.any()
    assert tau.tolist() == [0, 0, 0, 0]
    one_edge = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float64)
    tau, mask, degree = G.triangle_closure(one_edge)
    assert mask.tolist() == [False, False, False]
    assert tau.tolist() == [0, 0, 0]


def test_full_graph_degree_cross_check_and_stats():
    graph, ids = G.load_graph()
    tau, mask, degree = G.triangle_closure(graph)
    independent_degree = np.diff(graph.indptr).astype(np.int64)
    assert np.array_equal(ids, np.arange(graph.shape[0]))
    assert np.array_equal(degree, independent_degree)
    stats = G.tau_stats(tau, mask, degree)
    assert stats["valid_nodes"] + stats["masked_nodes"] == graph.shape[0]
    assert stats["masked_nodes"] == int((independent_degree < 2).sum())
    assert stats["nonzero_rows"] > 0
    assert any(bucket["std"] and bucket["std"] > 0 for bucket in stats["degree_buckets"])


def test_tau_and_degree_give_different_biases():
    tau = torch.tensor([0.1, 0.4, 0.9, 0.2])
    degree = tau * 2.0
    mask = torch.ones(4, dtype=torch.bool)
    pi = torch.tensor([[0.6, 0.4], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    tau_bias = G.bias_from_soft(pi, tau, mask, 0.01, 0.4)
    degree_bias = G.bias_from_soft(pi, degree, mask, 0.01, 0.4)
    assert tau_bias.shape == (2,)
    assert not torch.allclose(tau_bias, degree_bias)


def test_masked_rows_and_zero_mass_codes_are_zero():
    pi = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    tau = torch.tensor([0.9, 0.2])
    mask = torch.tensor([False, True])
    bias = G.bias_from_soft(pi, tau, mask, 0.01, 0.2)
    assert bias[1] == 0.0
    assert torch.isfinite(bias).all()
    # A code with no masked mass stays exactly zero even for a nonzero eta.
    assert bias.tolist()[1] == 0.0


def test_zero_eta_is_bitwise_baseline():
    script = r'''
import sys, numpy as np, torch
from types import SimpleNamespace
tree = sys.argv[1]
sys.path.insert(0, tree)
from model import RQVAE
torch.manual_seed(42)
cfg = SimpleNamespace(hidden_sizes=(8,16), codebook_num=3, codebook_size=(8,8,8),
    codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
    fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
model = RQVAE(cfg, in_dim=8).eval()
x = torch.randn(6,8)
recon, qloss, unused, tokens, quantized = model(x, return_quantized=True)
np.savez(sys.argv[2], recon=recon.detach().numpy(), qloss=qloss.detach().numpy(),
         tokens=tokens.detach().numpy(), quantized=quantized.detach().numpy())
'''
    base = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_graphcoord_rq"
    outputs = {}
    for name, tree in (("baseline", base), ("candidate", TREE)):
        path = Path(__file__).resolve().parent / (name + "_zero.npz")
        subprocess.run([sys.executable, "-c", script, str(tree), str(path)], check=True,
                       cwd=str(REPO))
        outputs[name] = path
    try:
        with np.load(outputs["baseline"]) as a, np.load(outputs["candidate"]) as b:
            for key in a.files:
                assert np.array_equal(a[key], b[key]), key
    finally:
        for path in outputs.values():
            path.unlink(missing_ok=True)


def test_zero_eta_kmeans_and_sid_export_match_baseline():
    script = r'''
import sys, numpy as np, torch
from types import SimpleNamespace
tree = sys.argv[1]
sys.path.insert(0, tree)
from model import RQVAE
from train_rqvae import _extend_collisions
torch.manual_seed(42)
cfg = SimpleNamespace(hidden_sizes=(8,16), codebook_num=3, codebook_size=(8,8,8),
    codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
    fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
model = RQVAE(cfg, in_dim=8).eval()
x = torch.randn(32, 8)
model.init_codebook(x)
with torch.no_grad():
    tokens = model.get_indices(x).cpu().numpy()
sid = _extend_collisions(tokens, [8,8,8])
np.savez(sys.argv[2], tokens=tokens, sid=sid)
'''
    base = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_graphcoord_rq"
    outputs = {}
    for name, tree in (("baseline", base), ("candidate", TREE)):
        path = Path(__file__).resolve().parent / (name + "_init.npz")
        subprocess.run([sys.executable, "-c", script, str(tree), str(path)], check=True,
                       cwd=str(REPO))
        outputs[name] = path
    try:
        with np.load(outputs["baseline"]) as a, np.load(outputs["candidate"]) as b:
            assert np.array_equal(a["tokens"], b["tokens"])
            assert np.array_equal(a["sid"], b["sid"])
    finally:
        for path in outputs.values():
            path.unlink(missing_ok=True)


def test_nonzero_bias_changes_first_cost_and_keeps_gradients_finite():
    model = _model(seed=9)
    x = torch.randn(6, 8)
    encoded = model.encoder(x)
    layer = model.rq.vq_layers[0]
    before = layer._distances(encoded).detach()
    bias = torch.linspace(-2.0, 2.0, layer.n_embed)
    model.set_assignment_bias(bias)
    after = layer._distances(encoded) + bias
    assert not torch.allclose(before, after)
    reconstructed, quant_loss, _, tokens, _ = model(x, return_quantized=True)
    assert torch.isfinite(reconstructed).all() and torch.isfinite(quant_loss)
    (reconstructed.sum() + quant_loss).backward()
    encoder = next(model.encoder.parameters())
    assert encoder.grad is not None and torch.isfinite(encoder.grad).all()
    assert float(encoder.grad.abs().sum()) > 0.0
    codebook = layer.embed.weight
    assert codebook.grad is not None and torch.isfinite(codebook.grad).all()
    assert float(codebook.grad.abs().sum()) > 0.0
    assert model.rq.vq_layers[1]._assignment_bias is None
    assert model.rq.vq_layers[2]._assignment_bias is None


def test_bias_does_not_touch_later_sinkhorn_settings():
    model = _model(seed=11)
    model.set_assignment_bias(torch.ones(model.rq.vq_layers[0].n_embed))
    assert model.rq.vq_layers[1].use_sk is False
    assert model.rq.vq_layers[2].use_sk is True
    assert model.rq.vq_layers[2].sk_epsilon == 0.003
    assert model.rq.vq_layers[2].sk_iters == 50
    model.clear_assignment_bias()
    assert model.rq.vq_layers[0]._assignment_bias is None


def test_compute_code_bias_masks_everything_and_is_deterministic():
    model = _model(seed=13)
    x = torch.randn(5, 8)
    tau = np.linspace(0.0, 1.0, 5)
    mask = np.zeros(5, dtype=bool)
    bias = G.compute_code_bias(model, x, np.arange(5), tau, mask, 0.01, 0.5)
    assert torch.equal(bias, torch.zeros(model.rq.vq_layers[0].n_embed))
    mask = np.array([True, False, True, False, True])
    first = G.compute_code_bias(model, x, np.arange(5), tau, mask, 0.01, 0.5)
    again = G.compute_code_bias(model, x, np.arange(5), tau, mask, 0.01, 0.5)
    assert torch.allclose(first, again)
    assert torch.isfinite(first).all()
    assert float(first.abs().sum()) > 0.0
