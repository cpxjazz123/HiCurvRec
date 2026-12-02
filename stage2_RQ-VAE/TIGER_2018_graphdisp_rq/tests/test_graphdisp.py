"""Issue #465: neighbour-degree dispersion and stratified L1 initialization."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from sklearn.cluster import KMeans
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphdisp as G  # noqa: E402
from model import RQVAE  # noqa: E402
import train_rqvae as T  # noqa: E402


def _csr(edges, n):
    rows, cols = [], []
    for left, right in edges:
        rows.extend((left, right))
        cols.extend((right, left))
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float64),
                              (rows, cols)), shape=(n, n))


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def _model(seed=7):
    torch.manual_seed(seed)
    return RQVAE(_cfg(), in_dim=8).eval()


def test_known_dispersion_k13_mixed_and_mask():
    k13 = _csr([(0, 1), (0, 2), (0, 3)], 4)
    disp, valid, deg = G.dispersion(k13)
    assert deg.tolist() == [3, 1, 1, 1]
    assert valid.tolist() == [True, False, False, False]
    assert disp[0] == pytest.approx(0.0)

    mixed = _csr([(0, 1), (0, 2), (2, 3), (2, 4), (2, 5), (2, 6)], 7)
    disp, valid, deg = G.dispersion(mixed)
    assert deg.tolist() == [2, 1, 5, 1, 1, 1, 1]
    assert valid[0] and valid[2]
    assert disp[0] == pytest.approx(2.0 / 3.0)
    assert disp[2] > 0.0

    isolated = _csr([], 3)
    disp, valid, deg = G.dispersion(isolated)
    assert valid.tolist() == [False, False, False]
    assert disp.tolist() == [0.0, 0.0, 0.0]
    assert deg.tolist() == [0, 0, 0]


def test_full_graph_stats_and_controls():
    adjacency, ids = G.load_graph()
    disp, valid, degrees = G.dispersion(adjacency)
    stats = G.disp_stats(disp, valid, degrees)
    assert np.array_equal(ids, np.arange(adjacency.shape[0]))
    assert stats["nodes"] == 9922
    assert stats["valid_nodes"] == 9882
    assert stats["masked_nodes"] == 40
    assert stats["isolated_nodes"] == 9
    assert stats["disp_degree_spearman"] is not None
    assert any(bucket["std"] > 0 for bucket in stats["degree_buckets"])
    control = G.neighbor_permutation_control(adjacency)
    assert control["local_multiset"]["changed_rows"] == 0
    assert control["local_multiset"]["max_abs_delta"] < 1e-12
    assert control["global_degree_labels"]["changed_rows"] > 0
    assert control["global_degree_labels"]["mean_abs_delta"] > 0
    degree_control = G.degree_replacement_control(disp, degrees, valid)
    assert degree_control["changed_rows"] > 0
    assert sum(degree_control["disp_quotas"]) == 256


def test_quota_largest_remainder():
    assert G.layer_quotas(np.asarray([1, 1, 1, 1]), 256) == [64, 64, 64, 64]
    assert G.layer_quotas(np.asarray([1, 2, 3, 4]), 256) == [26, 51, 77, 102]
    assert sum(G.layer_quotas(np.asarray([17, 0, 3, 9]), 64)) == 64


def test_stratified_centers_deterministic_and_single_fallback():
    rng = np.random.default_rng(11)
    features = rng.normal(size=(64, 8))
    signal = np.concatenate([np.full(16, 0.1), np.full(16, 0.5),
                             np.full(16, 0.9), np.full(16, 1.5)])
    valid = np.ones(64, dtype=bool)
    first, meta = G.stratified_centers(features, signal, valid, n_clusters=8)
    second, meta2 = G.stratified_centers(features, signal, valid, n_clusters=8)
    assert first.shape == (8, 8)
    assert np.array_equal(first, second)
    assert meta["mode"] == "four_layer"
    assert sum(meta["quotas"]) == 8
    assert meta2["centers_sha256"] == meta["centers_sha256"]

    single, single_meta = G.stratified_centers(
        features, np.zeros(64), np.ones(64, dtype=bool), n_clusters=8
    )
    expected = KMeans(n_clusters=8, n_init="auto", random_state=42).fit(features).cluster_centers_
    assert single_meta["mode"] == "single_layer"
    assert np.array_equal(single, expected.astype(np.float32))


def test_single_layer_includes_invalid_rows_like_baseline():
    rng = np.random.default_rng(12)
    features = rng.normal(size=(40, 8))
    valid = np.zeros(40, dtype=bool)
    valid[:24] = True
    centers, meta = G.stratified_centers(features, np.zeros(40), valid, n_clusters=8)
    expected = KMeans(n_clusters=8, n_init="auto", random_state=42).fit(features).cluster_centers_
    assert meta["mode"] == "single_layer"
    assert np.array_equal(centers, expected.astype(np.float32))


def test_custom_first_centers_match_baseline_initialization():
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(3))
    baseline = _model(seed=9)
    with torch.no_grad():
        baseline.init_codebook(x)
    centers = baseline.rq.vq_layers[0].embed.weight.detach().clone()
    custom = _model(seed=9)
    with torch.no_grad():
        custom.init_codebook(x, first_centers=centers)
    for level in range(3):
        assert torch.equal(baseline.rq.vq_layers[level].embed.weight,
                           custom.rq.vq_layers[level].embed.weight)
    with torch.no_grad():
        assert torch.equal(baseline.get_indices(x), custom.get_indices(x))


def test_loss_and_gradient_equal_after_equivalent_initialization():
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(4))
    baseline = _model(seed=13)
    with torch.no_grad():
        baseline.init_codebook(x)
    centers = baseline.rq.vq_layers[0].embed.weight.detach().clone()
    custom = _model(seed=13)
    with torch.no_grad():
        custom.init_codebook(x, first_centers=centers)
    baseline.train()
    custom.train()
    out_a = baseline(x, return_quantized=True)
    out_b = custom(x, return_quantized=True)
    loss_a = out_a[0].square().mean() + out_a[1]
    loss_b = out_b[0].square().mean() + out_b[1]
    assert torch.equal(loss_a, loss_b)
    loss_a.backward()
    loss_b.backward()
    for left, right in zip(baseline.parameters(), custom.parameters()):
        if left.grad is not None:
            assert torch.equal(left.grad, right.grad)


def test_trainer_wiring_and_fixed_constants():
    source = (TREE / "train_rqvae.py").read_text()
    assert T.ARM_NAME == "TIGER_2018_graphdisp_rq"
    assert T.DISP_SEED == 42
    assert T.DISP_CENTERS == 256
    assert T.DISP_LAYERS == 4
    assert "GD.stratified_centers" in source
    assert "first_centers=first_centers" in source
    assert "graphdisp_init.json" in source
    assert "graphdisp_centers_sha256" in source
    assert "disp_sha256" in source
    assert "mechanism=\"graph_diffusion_coordinate_readout + graphdisp_stratified_l1_init\"" in source
