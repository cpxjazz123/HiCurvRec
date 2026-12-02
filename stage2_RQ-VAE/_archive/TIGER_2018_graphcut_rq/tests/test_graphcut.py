"""Issue #471: normalized-cut split of overloaded first-level codes."""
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
import graphcut as G  # noqa: E402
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


def test_k5_bridge_is_split_between_the_two_cliques():
    edges = []
    for start in (0, 5):
        edges.extend((start + i, start + j) for i in range(5) for j in range(i + 1, 5))
    edges.append((0, 5))
    adjacency = _csr(edges, 10)
    subgraph = G.induced_subgraph(adjacency, np.arange(10))
    part = G.normalized_cut_partition(subgraph)
    assert part["feasible"] is True
    assert sorted(part["side_a"]) in ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])
    assert part["cross_edges"] == 1
    assert part["ncut"] == pytest.approx(2.0 / 21.0, abs=1e-12)


def test_star_plus_isolated_is_deterministic_and_records_the_isolated_node():
    adjacency = _csr([(0, 1), (0, 2), (0, 3)], 5)
    subgraph = G.induced_subgraph(adjacency, np.arange(5))
    first = G.normalized_cut_partition(subgraph)
    second = G.normalized_cut_partition(subgraph)
    assert first["feasible"] is True
    assert sorted(first["side_a"] + first["side_b"]) == list(range(5))
    assert first["side_a"] and first["side_b"]
    assert first["side_a"] == second["side_a"] and first["side_b"] == second["side_b"]
    assert first["isolated_nodes"] == [4]
    assert 4 in first["side_a"] or 4 in first["side_b"]


def test_degenerate_graphs_are_not_split():
    empty = sparse.csr_matrix((5, 5), dtype=np.float64)
    part = G.normalized_cut_partition(empty)
    assert part["feasible"] is False
    assert part["reason"] == "no_edges"
    one = sparse.csr_matrix((1, 1), dtype=np.float64)
    assert G.normalized_cut_partition(one)["reason"] == "too_small"


def test_centers_are_deterministic_and_zero_path_matches_baseline_kmeans():
    rng = np.random.default_rng(19)
    features = rng.normal(size=(60, 8)).astype(np.float32)
    ids = np.arange(60, dtype=np.int64)
    adjacency = _csr([(i, i + 1) for i in range(59)], 60)
    first, meta = G.build_first_level_centers(
        features, ids, adjacency, ids, n_clusters=6, threshold=999)
    second, meta2 = G.build_first_level_centers(
        features, ids, adjacency, ids, n_clusters=6, threshold=999)
    expected = KMeans(n_clusters=6, n_init="auto", random_state=42).fit(
        features).cluster_centers_.astype(np.float32)
    assert np.array_equal(first, second)
    assert np.array_equal(first, expected)
    assert meta["mode"] == "zero_structure"
    assert meta["splits"] == 0 and meta["actual_centers"] == 6
    assert meta["duplicate_pairs"] == 0 and meta["min_center_distance"] > 0
    assert meta2["centers_sha256"] == meta["centers_sha256"]


def test_one_overloaded_cluster_splits_and_total_stays_fixed():
    rng = np.random.default_rng(20)
    features = np.concatenate([
        rng.normal(-4.0, 0.1, size=(10, 8)),
        rng.normal(0.0, 0.1, size=(5, 8)),
        rng.normal(4.0, 0.1, size=(5, 8)),
    ]).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    edges = []
    for start in (0, 5):
        edges.extend((start + i, start + j) for i in range(5) for j in range(i + 1, 5))
    edges.append((0, 5))
    adjacency = _csr(edges, 20)
    centers, meta = G.build_first_level_centers(
        features, ids, adjacency, ids, n_clusters=3, threshold=6,
        hetero_threshold=0.0, min_split_size=10)
    assert centers.shape == (3, 8)
    assert meta["splits"] >= 1
    assert meta["actual_centers"] == 3
    assert meta["merged"]
    assert meta["duplicate_pairs"] == 0 and meta["min_center_distance"] > 0
    assert meta["split_only"]["centers"] > meta["both"]["centers"]
    assert meta["merge_only"]["centers"] < meta["both"]["centers"]
    assert meta["merged"][0]["x"] >= 0.0 and "ncut_before" in meta["merged"][0]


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
    assert T.ARM_NAME == "TIGER_2018_graphcut_rq"
    assert T.GRAPH_CUT_CENTERS == 256
    assert T.GRAPH_CUT_THRESHOLD_MULTIPLIER == 4
    assert T.GRAPH_CUT_MIN_SPLIT_SIZE == 30
    assert "GC.build_first_level_centers" in source
    assert "first_centers=first_centers" in source
    assert "graphcut_init.json" in source
    assert "graphcut_centers_sha256" in source
    assert "mechanism=\"graph_diffusion_coordinate_readout + graphcut_l1_init\"" in source


def test_structural_selector_ignores_close_centers_without_edges():
    centers = {0: np.asarray([0.0, 0.0]), 1: np.asarray([0.01, 0.0]),
               2: np.asarray([10.0, 10.0]), 3: np.asarray([10.0, 10.02])}
    assert np.linalg.norm(centers[0] - centers[1]) < np.linalg.norm(centers[2] - centers[3])
    scores = {(0, 1): 0.0, (2, 3): 0.25, (0, 2): 0.01, (1, 3): 0.01}
    selected = G.select_structural_pairs(scores, 1)
    assert selected == [(2, 3, 0.25)]


def test_hetero_trigger_prefers_the_heterogeneous_medium_code():
    labels = np.asarray([0] * 40 + [1] * 30 + [2] * 30, dtype=np.int64)
    l2_labels = np.concatenate([
        np.zeros(40, dtype=np.int64),
        np.arange(30, dtype=np.int64),
        np.zeros(30, dtype=np.int64),
    ])
    hetero, sizes = G.hetero_by_code(labels, l2_labels, 3)
    assert sizes.tolist() == [40, 30, 30]
    assert hetero[0] == pytest.approx(1.0 / 40.0)
    assert hetero[1] == pytest.approx(1.0)
    assert hetero[2] == pytest.approx(1.0 / 30.0)
    old_size = [code for code in range(3) if sizes[code] >= 35]
    new = G.triggered_codes(hetero, sizes, hetero_threshold=0.5, min_split_size=30)
    assert old_size == [0]
    assert new == [1]
