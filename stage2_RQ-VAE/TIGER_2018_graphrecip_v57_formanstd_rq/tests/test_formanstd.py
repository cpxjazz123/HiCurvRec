"""Issue #1137: standard augmented Forman target tests."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import formanstd as FS  # noqa: E402
import graphcoord as GC  # noqa: E402
import graphrecip as GR  # noqa: E402

IDENTITY = ROOT / "results/research/issue1137/TARGET_IDENTITY.json"
TARGET = ROOT / "results/research/issue1137/target/motif_recip_formanstd_coords.npz"


def _adj(n, pairs):
    rows, cols = [], []
    for i, j in pairs:
        rows += [i, j]; cols += [j, i]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _f(n, pairs):
    return FS.edge_curvatures(_adj(n, pairs))["forman"]


def _phase1():
    with np.load(ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz", allow_pickle=False) as d:
        return {k: np.asarray(d[k]) for k in d.files}


def test_known_forman_truth_table():
    cases = {
        "dyad": (2, [(0, 1)], [2]),
        "triangle": (3, [(0, 1), (1, 2), (2, 0)], [3, 3, 3]),
        "4cycle": (4, [(0, 1), (1, 2), (2, 3), (3, 0)], [0, 0, 0, 0]),
        "k4": (4, [(i, j) for i in range(4) for j in range(i + 1, 4)], [4] * 6),
        "star": (4, [(0, 1), (0, 2), (0, 3)], [0, 0, 0]),
        "p4": (4, [(0, 1), (1, 2), (2, 3)], [1, 0, 1]),
        "k23": (5, [(i, j) for i in range(2) for j in range(2, 5)], [-1] * 6),
        "k33": (6, [(i, j) for i in range(3) for j in range(3, 6)], [-2] * 9),
    }
    for name, (n, pairs, expected) in cases.items():
        got = _f(n, pairs)
        assert got.shape == (len(expected),), name
        assert np.array_equal(got, np.asarray(expected, dtype=np.float64)), name
        assert not np.allclose(got, 2.0 - np.zeros_like(got)) or name == "dyad", name


def test_two_minus_triangles_regression_would_fail():
    # triangle: standard=3, old 2-T=1; 4-cycle: standard=0, old=2.
    assert _f(3, [(0, 1), (1, 2), (2, 0)])[0] == 3.0
    assert _f(4, [(0, 1), (1, 2), (2, 3), (3, 0)])[0] == 0.0


def test_attached_graph_matches_real_target():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    cal = FS.edge_curvatures(graph)
    assert cal["forman_scale"] > 0
    assert np.isclose(np.mean(np.abs(cal["edge_curvatures"])), 1.0, atol=1e-12)
    assert np.allclose(cal["edge_curvatures"], cal["forman"] / cal["forman_scale"])


def test_zero_gate_is_bitwise_phase1():
    ref = _phase1()
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(ref["item_ids"], dtype=np.int64)
    arrays, identity = FS.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    assert identity["content_digest"] == str(ref["content_digest"].item())
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(arrays[key]), np.asarray(ref[key])), key


def test_beta_zero_component_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    cal = FS.edge_curvatures(graph)
    degree = np.asarray(cal["degree"])
    valid = degree > 0
    a = cal["adjacency"][valid][:, valid]
    from scipy.sparse.csgraph import connected_components
    ncomp, labels = connected_components(a, directed=False)
    full = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full[np.flatnonzero(valid)] = labels
    stats = FS.component_statistics(cal, labels, full, ncomp)
    betas = np.asarray(stats["beta"])
    if not np.any(betas == 0):
        # No zero component in the frozen graph; test the identity on a synthetic one.
        z = np.arange(10, dtype=np.float64).reshape(5, 2)
        out, _ = FS.compose_target(np.zeros(5, dtype=np.int64), z,
                                   _adj(5, [(0, 1), (1, 2), (2, 3), (3, 4)]),
                                   sparse.csr_matrix((5, 5)), np.asarray([1.0]),
                                   np.asarray([0.0]))
        assert np.array_equal(out, z)
        return
    l, _ = FS.combinatorial_laplacian(a)
    with np.load(ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz", allow_pickle=False) as d:
        z = np.asarray(d["coords"])[valid]
    out, _ = FS.compose_target(labels, z, a, l, np.asarray(stats["t"]), betas)
    idx = np.flatnonzero(betas[labels] == 0)
    assert np.array_equal(out[idx], z[idx])


def test_phase1_target_identity_and_masks():
    identity = json.loads(IDENTITY.read_text())
    assert identity["target_sha256"] == FS._sha256(TARGET)
    assert identity["components"] == 235
    assert identity["valid"] == 2052
    assert identity["forman_signed_min"] == -3.0 or identity["forman_signed_min"] < 0
    assert identity["forman_signed_max"] > identity["forman_signed_min"]
    assert identity["t_component_var"] > 0.0
    assert identity["gate"] == "curvature_component_heat"
    assert identity["beta_edge_degree_spearman"] is not None
    assert identity["coverage_moved_items"] >= 0
    for key in ("t_component_min", "t_component_max", "t_component_mean", "t_component_var",
                "max_t_lambda_max", "min_heat_rank", "beta_degree_term_var",
                "beta_triangle_term_var", "beta_triangle_term_corr"):
        assert key in identity, key


def test_heat_matrix_and_zero_mode(tmp_path):
    a = _adj(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    l, _ = FS.combinatorial_laplacian(a)
    z = np.eye(4, FS.RANK)
    out, h, values = FS.component_heat(l, z, 0.5)
    assert np.allclose(h, h.T, atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(h), np.abs(np.linalg.eigvalsh(h)), atol=1e-10)
    assert np.allclose(h.sum(axis=0), 1.0, atol=1e-10)
    p0 = np.ones((4, 4)) / 4.0
    assert np.allclose(p0 @ out, p0 @ z, atol=1e-10)


def test_heat_underflow_is_allowed():
    l = sparse.csr_matrix((2, 2))
    z = np.zeros((2, FS.RANK)); z[0, 0] = 1.0
    out, h, values = FS.component_heat(l, z, 0.0 + 1e-12)
    assert np.isfinite(out).all() and np.isfinite(h).all()


def test_source_has_no_old_formula_or_training_entry():
    text = (TREE / "formanstd.py").read_text()
    for bad in ("2 - triangles", "2-#triangles", "2 - #", "sqrt(d)", "G\u00b2", "G2"):
        assert bad not in text, bad
    train = (TREE / "train_rqvae.py").read_text()
    assert "formanstd" in train and "motif_recip_formanstd_coords.npz" in train
    assert "formannorm" not in train
