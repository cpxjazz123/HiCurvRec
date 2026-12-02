"""Issue #479: parent-group normalized-cut split of L2 hub codes."""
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
import graphhub as G  # noqa: E402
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


def test_parent_groups_split_on_cross_edge():
    l1 = np.asarray([0] * 5 + [1] * 5, dtype=np.int64)
    members = np.arange(10, dtype=np.int64)
    adjacency = _csr([(0, 5)], 10)
    groups, parents, aggregate, counts = G.parent_group_graph(
        l1, members, adjacency, np.arange(10, dtype=np.int64))
    assert sorted(parents.tolist()) == [0, 1]
    assert sorted(len(groups[p]) for p in parents.tolist()) == [5, 5]
    assert aggregate.nnz == 2
    part = G.normalized_cut_partition(aggregate)
    assert part["feasible"] is True
    assert part["side_a_size"] == 1 and part["side_b_size"] == 1


def test_parent_code_cross_edge_uses_aggregate_branch():
    rng = np.random.default_rng(50)
    features = np.concatenate([
        rng.normal(-4.0, 0.1, size=(10, 8)),
        rng.normal(0.0, 0.1, size=(5, 8)),
        rng.normal(4.0, 0.1, size=(5, 8)),
    ]).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    l1 = np.asarray([0] * 5 + [1] * 5 + [2] * 10, dtype=np.int64)
    adjacency = _csr([(0, 5)], 20)
    _, meta = G.build_second_level_centers(
        features, l1, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    modes = [item["partition_mode"] for item in meta["split_details"]]
    assert any(mode.startswith("parent_aggregate_") for mode in modes)
    assert meta["actual_centers"] == 3
    assert meta["partition_coverage"]["eligible"] == sum(
        meta["partition_coverage"][key] for key in ("fiedler", "structureless_kmeans", "skipped"))


def test_no_parent_cross_edge_uses_structureless_fallback():
    rng = np.random.default_rng(51)
    features = np.concatenate([
        rng.normal(-4.0, 0.1, size=(10, 8)),
        rng.normal(0.0, 0.1, size=(5, 8)),
        rng.normal(4.0, 0.1, size=(5, 8)),
    ]).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    l1 = np.asarray([0] * 5 + [1] * 5 + [2] * 10, dtype=np.int64)
    adjacency = _csr([(0, 1), (1, 2), (5, 6), (6, 7),
                      (10, 11), (11, 12)], 20)
    first, meta = G.build_second_level_centers(
        features, l1, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    second, _ = G.build_second_level_centers(
        features, l1, ids, adjacency, ids, n_clusters=3, hetero_threshold=0.0,
        min_split_size=10)
    assert np.array_equal(first, second)
    assert any(item["partition_mode"] == "structureless_kmeans"
               for item in meta["split_details"])
    assert meta["partition_coverage"]["sum"] == meta["partition_coverage"]["eligible"]
    assert meta["duplicate_pairs"] == 0


def test_zero_path_matches_baseline_kmeans():
    rng = np.random.default_rng(52)
    features = rng.normal(size=(60, 8)).astype(np.float32)
    ids = np.arange(60, dtype=np.int64)
    l1 = np.zeros(60, dtype=np.int64)
    adjacency = _csr([(i, i + 1) for i in range(59)], 60)
    first, meta = G.build_second_level_centers(
        features, l1, ids, adjacency, ids, n_clusters=6, hetero_threshold=2.0)
    expected = KMeans(n_clusters=6, n_init="auto", random_state=42).fit(
        features).cluster_centers_.astype(np.float32)
    assert np.array_equal(first, expected)
    assert meta["mode"] == "zero_structure"


def test_l1_and_l3_paths_are_structural_baseline():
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
    # L3 remains the baseline initializer on whatever L2 residual results.
    source = (TREE / "train_rqvae.py").read_text()
    assert "vq_layers[2].init_codebook(l2_residual, device)" in source


def test_equivalent_centers_reproduce_all_levels_and_loss():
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
    baseline.train(); custom.train()
    out_a = baseline(x, return_quantized=True); out_b = custom(x, return_quantized=True)
    loss_a = out_a[0].square().mean() + out_a[1]
    loss_b = out_b[0].square().mean() + out_b[1]
    assert torch.equal(loss_a, loss_b)
    loss_a.backward(); loss_b.backward()
    for left, right in zip(baseline.parameters(), custom.parameters()):
        if left.grad is not None:
            assert torch.equal(left.grad, right.grad)


def test_trainer_wiring_and_constants():
    source = (TREE / "train_rqvae.py").read_text()
    assert T.ARM_NAME == "TIGER_2018_graphhub_rq"
    assert T.GRAPH_HUB_CENTERS == 256
    assert T.GRAPH_HUB_MIN_SPLIT_SIZE == 30
    assert "GH.build_second_level_centers" in source
    assert "graphhub_init.json" in source
    assert "graphhub_centers_sha256" in source
    assert "mechanism=\"graph_diffusion_coordinate_readout + graphhub_l2_parent_split\"" in source
