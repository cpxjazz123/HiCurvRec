"""Issue #1138: degree-orthogonalized Forman target tests."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import formanorth as FS  # noqa: E402
import graphrecip as GR  # noqa: E402

IDENTITY = ROOT / "results/research/issue1138/TARGET_IDENTITY.json"
HOST_INPUTS = (
    ROOT / "assets/behavior_graph_2018/forward.npz",
    ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
)
MISSING = [str(p.relative_to(ROOT)) for p in HOST_INPUTS if not p.exists()]
pytestmark = pytest.mark.skipif(
    bool(MISSING),
    reason="host-local assets missing: " + ", ".join(MISSING) if MISSING else "",
)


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


def _graph():
    return GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")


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


def test_residual_is_triangle_deviation_within_degree_stratum():
    # triangle edges (d_i,d_j)=(2,2), T=1; disjoint 4-cycle edges also (2,2), T=0.
    graph = _adj(7, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)])
    cal = FS.edge_curvatures(graph)
    assert np.all(cal["strata"] == np.array([2, 2]))
    tri = cal["triangles"] > 0
    assert int(tri.sum()) == 3
    assert np.allclose(cal["forman_orth"][tri], 12.0 / 7.0, atol=1e-12)
    assert np.allclose(cal["forman_orth"][~tri], -9.0 / 7.0, atol=1e-12)
    assert np.allclose(cal["forman_orth"], 3.0 * (cal["triangles"] - tri.mean()), atol=1e-12)


def test_same_stratum_constant_graph_has_zero_residual():
    # Four disjoint triangles: every edge is (2,2,T=1); residual is identically zero.
    graph = _adj(12, [(3 * b, 3 * b + 1) for b in range(4)] +
                 [(3 * b + 1, 3 * b + 2) for b in range(4)] +
                 [(3 * b + 2, 3 * b) for b in range(4)])
    cal = FS.edge_curvatures(graph)
    assert np.allclose(cal["forman_orth"], 0.0)
    assert cal["forman_scale"] == 0.0
    assert np.array_equal(cal["edge_curvatures"], np.zeros_like(cal["forman"]))


def test_zero_residual_auto_gate_is_bitwise_phase1(monkeypatch):
    ref = _phase1()
    real = _graph()
    base = FS.edge_curvatures(real)

    def zeroed(_graph):
        cal = dict(base)
        cal["forman_orth"] = np.zeros_like(base["forman"])
        cal["edge_curvatures"] = np.zeros_like(base["forman"])
        cal["raw_edge_curvatures"] = base["raw_edge_curvatures"].copy()
        cal["forman_scale"] = 0.0
        return cal

    monkeypatch.setattr(FS, "edge_curvatures", zeroed)
    ids = np.asarray(ref["item_ids"], dtype=np.int64)
    arrays, identity = FS.build_target(real, ids)
    assert identity["gate"] == "zero_curvature_phase1"
    assert identity["content_digest"] == str(ref["content_digest"].item())
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(arrays[key]), np.asarray(ref[key])), key


def test_degree_orthogonality_and_raw_control(monkeypatch):
    graph = _graph()
    cal = FS.edge_curvatures(graph)
    degree = np.asarray(cal["degree"], dtype=np.float64)
    edge_degree = degree[cal["edges"][:, 0]] + degree[cal["edges"][:, 1]]
    rho = FS._safe_spearman(cal["edge_curvatures"], edge_degree)
    raw_rho = FS._safe_spearman(cal["raw_edge_curvatures"], edge_degree)
    assert abs(rho) <= 0.3, rho
    assert abs(raw_rho) > 0.9, raw_rho

    def unorthogonalized(_graph):
        out = dict(cal)
        out["edge_curvatures"] = np.asarray(cal["raw_edge_curvatures"], dtype=np.float64).copy()
        return out

    monkeypatch.setattr(FS, "edge_curvatures", unorthogonalized)
    mutated = FS.edge_curvatures(graph)
    assert abs(FS._safe_spearman(mutated["edge_curvatures"], edge_degree)) > 0.3


def test_zero_gate_is_bitwise_phase1():
    ref = _phase1()
    ids = np.asarray(ref["item_ids"], dtype=np.int64)
    arrays, identity = FS.build_target(_graph(), ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    assert identity["content_digest"] == str(ref["content_digest"].item())
    assert identity["quality_gate"]["status"] == "PASS"
    assert identity["excluded_rank_coverage"] == 0.0
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(arrays[key]), np.asarray(ref[key])), key


def test_beta_zero_component_is_bitwise_phase1():
    cal = FS.edge_curvatures(_graph())
    degree = np.asarray(cal["degree"])
    valid = degree > 0
    a = cal["adjacency"][valid][:, valid]
    from scipy.sparse.csgraph import connected_components
    ncomp, labels = connected_components(a, directed=False)
    full = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full[np.flatnonzero(valid)] = labels
    stats = FS.component_statistics(cal, labels, full, ncomp)
    betas = np.asarray(stats["beta"])
    with np.load(ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz", allow_pickle=False) as d:
        z = np.asarray(d["coords"])[valid]
    l, _ = FS.combinatorial_laplacian(a)
    out, _ = FS.compose_target(labels, z, a, l, np.asarray(stats["t"]), np.zeros_like(betas))
    assert np.array_equal(out, z)


def test_heat_matrix_and_zero_mode():
    a = _adj(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    l, _ = FS.combinatorial_laplacian(a)
    z = np.eye(4, FS.RANK)
    out, h, values = FS.component_heat(l, z, 0.5)
    assert np.allclose(h, h.T, atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(h), np.abs(np.linalg.eigvalsh(h)), atol=1e-10)
    assert np.allclose(h.sum(axis=0), 1.0, atol=1e-10)
    p0 = np.ones((4, 4)) / 4.0
    assert np.allclose(p0 @ out, p0 @ z, atol=1e-10)


def test_target_is_reproducible_without_committed_npz(tmp_path):
    identity = json.loads(IDENTITY.read_text())
    ref = _phase1()
    ids = np.asarray(ref["item_ids"], dtype=np.int64)
    arrays, built = FS.build_target(_graph(), ids)
    target, saved_identity = FS.save_target(arrays, built, tmp_path / "target.npz", tmp_path / "identity.json")
    saved = json.loads(saved_identity.read_text())
    assert built["quality_gate"]["status"] == "PASS"
    assert built["content_digest"] == identity["content_digest"]
    assert hashlib.sha256(target.read_bytes()).hexdigest() == identity["target_sha256"]
    assert saved["target_digest"] == identity["target_digest"]


def test_target_identity_gate_and_disclosure_fields():
    identity = json.loads(IDENTITY.read_text())
    gate = identity["quality_gate"]
    assert gate["status"] == "PASS"
    assert abs(identity["edge_degree_spearman"]) <= 0.3
    assert identity["moved_fraction"] >= 0.05
    assert identity["t_component_var"] > 0.0
    assert identity["distinct_r_values"] >= 3
    assert identity["rank_scope"] == "components with size>=8"
    assert identity["excluded_rank_coverage"] >= 0.0
    assert len(identity["displacement_norm_per_component"]) == identity["components"]
    assert identity["beta_nonzero_coverage_items"] == identity["beta_nonzero_items"]
    assert isinstance(identity["beta_nonzero_coverage_items"], int)
    assert 0.0 <= identity["beta_nonzero_coverage_fraction"] <= 1.0
    assert identity["orth_triangle_pearson"] is not None
    assert identity["target_path_rel"].endswith("motif_recip_formanorth_coords.npz")
    assert identity["host_local"] is True
    assert identity["git_reproducible"] is False
    assert len(identity["host_inputs"]) == 2
    assert {x["path"] for x in identity["host_inputs"]} == {
        "assets/behavior_graph_2018/forward.npz",
        "results/research/issue956/graphrecip_k64_base_coords.npz",
    }
    assert all(len(x["sha256"]) == 64 for x in identity["host_inputs"])
    assert identity["moved_threshold"] == 1e-8
    assert abs(identity["mean_displacement_norm"] - identity["moved_norm_mean"]) < 1e-12
    assert identity["beta_zero_components"] == 218
    assert identity["beta_degree_component_spearman"] is not None


def test_trainer_refuses_non_pass_gate():
    train = (TREE / "train_rqvae.py").read_text()
    assert "quality_gate" in train and "refusing to train" in train
    assert "formanorth" in train and "motif_recip_formanorth_coords.npz" in train
    assert "formanstd" not in train and "formannorm" not in train


def test_source_has_no_degenerate_constant_assertion():
    text = (TREE / "formanorth.py").read_text()
    for bad in ("2 - triangles", "2-#triangles", "2 - #", "sqrt(d)", "G\u00b2", "G2"):
        assert bad not in text, bad
    test_text = Path(__file__).read_text()
    assert ("2.0 - np." + "zeros_like(got)") not in test_text
