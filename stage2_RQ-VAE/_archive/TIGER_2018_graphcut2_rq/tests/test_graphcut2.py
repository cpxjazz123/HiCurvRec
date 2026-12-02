"""Issue #476: normalized-cut split of overloaded L2 codes."""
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
import graphcut2 as G  # noqa: E402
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
    part = G.normalized_cut_partition(_csr(edges, 10))
    assert part["feasible"] is True
    assert sorted(part["side_a"]) in ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])
    assert part["cross_edges"] == 1
    assert part["ncut"] == pytest.approx(2.0 / 21.0, abs=1e-12)


def test_hetero_and_eligibility_are_size_and_median_only():
    labels = np.asarray([0] * 40 + [1] * 30 + [2] * 30, dtype=np.int64)
    l3 = np.concatenate([np.zeros(40, dtype=np.int64),
                         np.arange(30, dtype=np.int64),
                         np.zeros(30, dtype=np.int64)])
    hetero, sizes = G.hetero_by_code(labels, l3, 3)
    assert sizes.tolist() == [40, 30, 30]
    assert hetero[0] == pytest.approx(1.0 / 40.0)
    assert hetero[1] == pytest.approx(1.0)
    assert hetero[2] == pytest.approx(1.0 / 30.0)
    assert G.triggered_codes(hetero, sizes, hetero_threshold=0.5,
                             min_split_size=30) == [1]


def test_centers_zero_path_and_real_split_conservation():
    rng = np.random.default_rng(40)
    features = np.concatenate([
        rng.normal(-4.0, 0.1, size=(10, 8)),
        rng.normal(0.0, 0.1, size=(5, 8)),
        rng.normal(4.0, 0.1, size=(5, 8)),
    ]).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9),
             (10, 11), (11, 12), (12, 13), (13, 14), (15, 16), (16, 17),
             (17, 18), (18, 19)]
    adjacency = _csr(edges, 20)
    zero, zero_meta = G.build_second_level_centers(
        features, ids, adjacency, ids, n_clusters=3, hetero_threshold=2.0)
    expected = KMeans(n_clusters=3, n_init="auto", random_state=42).fit(
        features).cluster_centers_.astype(np.float32)
    assert np.array_equal(zero, expected)
    assert zero_meta["mode"] == "zero_structure"
    split, meta = G.build_second_level_centers(
        features, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    assert split.shape == (3, 8)
    assert meta["actual_centers"] == 3
    assert meta["split_only"]["centers"] > meta["both"]["centers"]
    assert meta["merge_only"]["centers"] < meta["both"]["centers"]
    assert meta["duplicate_pairs"] == 0 and meta["min_center_distance"] > 0


def test_l1_initialization_is_untouched_by_l2_candidate():
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(3))
    baseline = _model(seed=9)
    with torch.no_grad():
        baseline.init_codebook(x)
    custom = _model(seed=9)
    with torch.no_grad():
        encoded = custom.encoder(x)
        custom.rq.vq_layers[0].init_codebook(encoded, x.device)
    assert torch.equal(baseline.rq.vq_layers[0].embed.weight,
                       custom.rq.vq_layers[0].embed.weight)


def test_equivalent_baseline_centers_reproduce_all_three_levels():
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(4))
    baseline = _model(seed=13)
    with torch.no_grad():
        baseline.init_codebook(x)
    centers = [baseline.rq.vq_layers[level].embed.weight.detach().clone()
               for level in range(3)]
    custom = _model(seed=13)
    with torch.no_grad():
        custom.init_codebook(x, first_centers=centers[0], second_centers=centers[1])
    for level in range(3):
        assert torch.equal(baseline.rq.vq_layers[level].embed.weight,
                           custom.rq.vq_layers[level].embed.weight)


def test_loss_quant_coordinate_gradient_equal_after_equivalent_init():
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(5))
    baseline = _model(seed=17)
    with torch.no_grad():
        baseline.init_codebook(x)
    centers = [baseline.rq.vq_layers[level].embed.weight.detach().clone()
               for level in range(3)]
    custom = _model(seed=17)
    with torch.no_grad():
        custom.init_codebook(x, first_centers=centers[0], second_centers=centers[1])
    baseline.train(); custom.train()
    out_a = baseline(x, return_quantized=True)
    out_b = custom(x, return_quantized=True)
    loss_a = out_a[0].square().mean() + out_a[1]
    loss_b = out_b[0].square().mean() + out_b[1]
    assert torch.equal(loss_a, loss_b)
    assert torch.equal(out_a[1], out_b[1])
    loss_a.backward(); loss_b.backward()
    for left, right in zip(baseline.parameters(), custom.parameters()):
        if left.grad is not None:
            assert torch.equal(left.grad, right.grad)


def test_trainer_wiring_and_fixed_constants():
    source = (TREE / "train_rqvae.py").read_text()
    assert T.ARM_NAME == "TIGER_2018_graphcut2_rq"
    assert T.GRAPH_CUT2_CENTERS == 256
    assert T.GRAPH_CUT2_MIN_SPLIT_SIZE == 30
    assert "GC.build_second_level_centers" in source
    assert "graphcut2_init.json" in source
    assert "graphcut2_centers_sha256" in source
    assert "mechanism=\"graph_diffusion_coordinate_readout + graphcut2_l2_init\"" in source


def test_global_l2_members_are_not_grouped_by_l1_parent():
    l1_parent = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64)
    l2_labels = np.asarray([0, 0, 0, 0, 1, 1], dtype=np.int64)
    members = G.global_members(l2_labels, 0)
    assert members.tolist() == [0, 1, 2, 3]
    assert set(l1_parent[members].tolist()) == {0, 1}


def test_structureless_fallback_for_eligible_code_with_no_internal_edges():
    rng = np.random.default_rng(41)
    features = np.concatenate([
        rng.normal(-4.0, 0.1, size=(10, 8)),
        rng.normal(0.0, 0.1, size=(5, 8)),
        rng.normal(4.0, 0.1, size=(5, 8)),
    ]).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    # Code 0 members have no internal edges; other nodes only connect in their group.
    adjacency = _csr([(10, 11), (11, 12), (12, 13), (13, 14),
                      (15, 16), (16, 17), (17, 18), (18, 19)], 20)
    first, meta = G.build_second_level_centers(
        features, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    second, meta2 = G.build_second_level_centers(
        features, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    assert np.array_equal(first, second)
    assert meta["split_details"]
    structureless = [item for item in meta["split_details"]
                     if item["partition_mode"] == "structureless_kmeans"]
    assert structureless
    assert all(item["projected_edge_density"] == 0.0 for item in structureless)
    coverage = meta["partition_coverage"]
    assert coverage["fiedler"] + coverage["structureless_kmeans"] + coverage["skipped"] == coverage["eligible"]
    assert coverage["member_sum"] == coverage["eligible_members"]
    assert meta["actual_centers"] == 3
    assert meta["duplicate_pairs"] == 0


def test_same_size_code_with_internal_edges_stays_on_graph_branch():
    rng = np.random.default_rng(42)
    features = np.concatenate([
        rng.normal(-4.0, 0.1, size=(10, 8)),
        rng.normal(0.0, 0.1, size=(5, 8)),
        rng.normal(4.0, 0.1, size=(5, 8)),
    ]).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    edges += [(5 + i, 5 + j) for i in range(5) for j in range(i + 1, 5)]
    edges.append((0, 5))
    adjacency = _csr(edges, 20)
    _, meta = G.build_second_level_centers(
        features, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    modes = {item["partition_mode"] for item in meta["split_details"]}
    assert "structureless_kmeans" not in modes
    assert "fiedler" in modes or "components" in modes or "fiedler_core" in modes
