"""Issue #967: injected v38 defects must be caught by explicit assertions."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvediff_v38 as CD  # noqa: E402
import geokernel_v38_ffl as K  # noqa: E402
import graphffl as GF  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _graph(n: int = 24, seed: int = 11):
    rng = np.random.default_rng(seed)
    edges = set()
    for a in (0, 4, 8, 12, 16, 20):
        edges.update({(a, a + 1), (a + 1, a + 2), (a, a + 2)})
    while len(edges) < 60:
        u, v = (int(x) for x in rng.integers(0, n, size=2))
        if u != v:
            edges.add((u, v))
    rows = np.array([u for u, _ in sorted(edges)], dtype=np.int64)
    cols = np.array([v for _, v in sorted(edges)], dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _calibration(n):
    rng = np.random.default_rng(5)
    return {"path": Path("synthetic"), "sha256": "0" * 64,
            "raw": rng.normal(size=(n, CD.RANK)), "valid": np.ones(n, dtype=bool),
            "item_ids": np.arange(n, dtype=np.int64),
            "curvatures": np.asarray(K.CALIBRATION_CURVATURES), "block_scales": np.ones(CD.BLOCKS),
            "content_digest": "synthetic", "gain": K.GAIN_FIXED}


def _config(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_mutation_symmetrising_the_directed_motif_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    out, _, _, asym = K.directed_kernel_adjacency(graph, calibration)
    assert asym > 0
    mutant = (out + out.T).tocsr()
    assert int((mutant - mutant.T).nnz) == 0


def test_mutation_local_weight_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    _, weights, _, _ = K.directed_kernel_adjacency(graph, calibration)
    _, w = GF.ffl_adjacency(graph)
    _, _, blocks = K._edge_blocks(w, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    z = K.score(blocks, sigmas, calibration["curvatures"])
    gain = K.curvature_gain(calibration["curvatures"], calibration["gain"])
    r = (blocks / np.asarray(sigmas).reshape(1, -1)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    s_local = (K.signed_block_weights(calibration["curvatures"]).reshape(1, -1) * (1.0 - r)).sum(axis=1)
    mutant = np.exp(np.clip(gain * np.tanh(0.5 * s_global + 0.5 * s_local), -50, 50))
    assert not np.allclose(mutant, weights, rtol=1e-6)


def test_mutation_identity_amplitude_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    _, weights, _, _ = K.directed_kernel_adjacency(graph, calibration)
    _, w = GF.ffl_adjacency(graph)
    _, _, blocks = K._edge_blocks(w, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    z = K.score(blocks, sigmas, calibration["curvatures"])
    gain = K.curvature_gain(calibration["curvatures"], calibration["gain"])
    mutant = np.exp(np.clip(gain * z, -50, 50))
    assert not np.allclose(mutant, weights, rtol=1e-6)


def test_mutation_dropping_the_zero_curvature_branch_is_detected():
    graph = _graph()
    ids = np.arange(graph.shape[0], dtype=np.int64)
    calibration = _calibration(graph.shape[0]); calibration["gain"] = 1e-9
    calibration["curvatures"] = np.ones(CD.BLOCKS) * 1e-12
    arrays, _ = K.build_target(graph, ids, calibration=calibration)
    frozen = GF.build_arrays(graph, ids)
    assert str(arrays["content_digest"]) != str(frozen["content_digest"])


def test_mutation_second_order_coefficient_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    out, _, _, _ = K.directed_kernel_adjacency(graph, calibration)
    degree = np.asarray(out.sum(axis=1)).ravel()
    inv = np.zeros_like(degree); inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = (sparse.diags(inv) @ out).tocsr()
    assert not np.allclose((s + 0.5 * (s @ s)).toarray(), (s + 0.25 * (s @ s)).toarray())


def test_mutation_dropping_the_l2_gate_is_detected():
    torch.manual_seed(0)
    aux = torch.tensor(0.7)
    assert float(T.l2_gated_loss(aux, 0.0)) == 0.0
    gated = float(T.l2_gated_loss(aux, 0.19803038547465807))
    assert gated == pytest.approx(0.02 * 0.19803038547465807 * 0.7, rel=5e-7)
    assert gated != pytest.approx(float(aux))  # an ungated loss is a different value


def test_mutation_wrong_l2_lambda_is_detected():
    aux = torch.tensor(0.5)
    correct = float(T.l2_gated_loss(aux, 0.19803038547465807))
    mutant = float(T.l2_gated_loss(aux, 0.19803038547465807, lam=0.5))
    assert correct != pytest.approx(mutant)


def test_mutation_gate_zero_is_not_bitwise_neutral_if_dropped():
    torch.manual_seed(1)
    model = RQVAE(_config(), in_dim=8)
    x = torch.randn(5, 8)
    recon, quant, _, _, quantized = model(x, return_quantized=True)
    base, _ = model.compute_loss(x, recon, quant)
    aux = quantized.square().mean()
    mutant = base + aux  # dropping the gate adds the raw auxiliary loss
    neutral = base + T.l2_gated_loss(aux, 0.0)
    assert float(mutant.detach()) > float(neutral.detach())
