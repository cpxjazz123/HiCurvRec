"""Issue #1141: curvature-weighted L1 prefix partition."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/stage2_runtime/contract.py").is_file())
sys.path.insert(0, str(TREE))
import l1curv as LC  # noqa: E402
import train_rqvae as T  # noqa: E402

BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
BASE_SID = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json"
GRAPH = ROOT.joinpath(*LC.GRAPH_REL)


def _graph(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _synthetic_edges():
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    rows = np.asarray([u for u, v in edges], dtype=np.int64)
    cols = np.asarray([v for u, v in edges], dtype=np.int64)
    return {"rows": rows, "cols": cols, "cut_cost": np.ones(len(edges), dtype=np.float64)}


def _extend(tokens, sizes):
    groups = {}
    for item, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(int(v) for v in row), []).append(item)
    offsets = np.cumsum([0, *sizes], dtype=np.int64)
    out = np.empty((len(tokens), tokens.shape[1] + 1), dtype=np.int64)
    for row, items in groups.items():
        for occurrence, item in enumerate(items):
            out[item, :-1] = row
            out[item, -1] = offsets[-1] + occurrence
    return out


def test_known_small_graph_orthogonal_curvature_and_cost_are_exact():
    graph = _graph([(0, 1), (0, 4), (1, 2), (1, 3), (2, 3)], 5)
    edges = LC.forman_edges(graph)
    assert edges["n_edges"] == 5
    assert np.array_equal(edges["rows"], np.asarray([0, 0, 1, 1, 2]))
    assert np.array_equal(edges["cols"], np.asarray([1, 4, 2, 3, 3]))
    assert np.allclose(edges["curvature"], [-1.0, 1.0, 2.0, 2.0, 3.0])
    assert np.allclose(edges["curvature_orth"], [-2.0, 0.0, 1.0, 1.0, 0.0])
    assert edges["scale"] == pytest.approx(0.8)
    assert np.allclose(edges["fhat"], [-2.5, 0.0, 1.25, 1.25, 0.0])
    spread = float(np.std(edges["fhat"]))
    z = (edges["fhat"] - float(np.mean(edges["fhat"]))) / spread
    assert np.allclose(edges["cut_cost"], np.exp(np.clip(z, -3.0, 3.0)))
    assert edges["uniform_curvature"] is False
    assert edges["clip_fraction"] == pytest.approx(0.0)


def test_zero_curvature_and_eta_zero_are_bitwise_identity():
    graph = _graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], 6)
    edges = LC.forman_edges(graph)
    assert edges["uniform_curvature"] is True
    assert np.all(edges["cut_cost"] == 0.0)
    rng = np.random.default_rng(42)
    latents = rng.normal(size=(8, 4))
    centroids = rng.normal(size=(4, 4))
    base = np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    zero = LC.assign_l1(latents, centroids, base, edges)
    assert np.array_equal(zero["labels"], base)
    assert zero["identity_zero_curvature"] is True
    assert zero["fallback"] == "zero_flow"

    signal_edges = LC.forman_edges(_graph([(0, 1), (0, 4), (1, 2), (1, 3), (2, 3)], 5))
    signal = LC.assign_l1(latents[:5], centroids, base[:5], signal_edges, eta=0.0)
    assert np.array_equal(signal["labels"], base[:5])
    assert signal["fallback"] == "zero_flow"


def test_refinement_reduces_cut_and_is_deterministic():
    edges = _synthetic_edges()
    latents = np.zeros((6, 2), dtype=np.float64)
    centroids = np.zeros((2, 2), dtype=np.float64)
    base = np.asarray([0, 0, 1, 0, 1, 1], dtype=np.int64)
    first = LC.assign_l1(latents, centroids, base, edges, eta=1.0, capacity=6)
    second = LC.assign_l1(latents, centroids, base, edges, eta=1.0, capacity=6)
    assert np.array_equal(first["labels"], second["labels"])
    assert first["raw_changed"] is True
    assert first["cut_after"] < first["cut_before"]
    assert first["cut_reduction"] > 0.0


def test_capacity_guard_preserves_bucket_bound_and_determinism():
    n = 40
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rows = np.asarray([u for u, v in edges], dtype=np.int64)
    cols = np.asarray([v for u, v in edges], dtype=np.int64)
    diagnostics = {"rows": rows, "cols": cols, "cut_cost": np.ones(len(edges), dtype=np.float64)}
    rng = np.random.default_rng(7)
    latents = rng.normal(size=(n, 4))
    centroids = rng.normal(size=(8, 4))
    base = np.arange(n, dtype=np.int64) % 8
    first = LC.assign_l1(latents, centroids, base, diagnostics, eta=100.0)
    second = LC.assign_l1(latents, centroids, base, diagnostics, eta=100.0)
    assert np.array_equal(first["labels"], second["labels"])
    counts = np.bincount(first["labels"], minlength=8)
    base_counts = np.bincount(base, minlength=8)
    assert int(counts.max()) <= int(base_counts.max())
    assert int((counts > 0).sum()) == int((base_counts > 0).sum())


def test_production_gate_falls_back_on_upper_and_lower_bounds():
    edges = _synthetic_edges()
    latents = np.zeros((6, 2), dtype=np.float64)
    centroids = np.zeros((2, 2), dtype=np.float64)
    base = np.asarray([0, 0, 1, 0, 1, 1], dtype=np.int64)
    high = LC.assign_l1(latents, centroids, base, edges, eta=1.0, capacity=6,
                        gate=True, max_reassign_fraction=0.01)
    assert high["fallback"] == "reassignment_upper_bound"
    assert np.array_equal(high["labels"], base)
    low = LC.assign_l1(latents, centroids, base, edges, eta=1.0, capacity=6,
                       gate=True, min_reassign_fraction=0.9)
    assert low["fallback"] == "below_min_reassignment"
    assert np.array_equal(low["labels"], base)
    cut = LC.assign_l1(latents, centroids, base, edges, eta=1.0, capacity=6,
                       gate=True, min_reassign_fraction=0.0, max_reassign_fraction=1.0,
                       min_cut_reduction=0.99)
    assert cut["fallback"] == "cut_reduction_below_minimum"
    assert np.array_equal(cut["labels"], base)


def test_jaccard_and_occupancy_are_consistent():
    labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
    assert LC.same_code_jaccard(labels, labels, 2) == pytest.approx(1.0)
    occ = LC.occupancy(labels)
    assert occ["l1_unique"] == 2
    assert occ["l1_max_bucket"] == 2


def test_model_contract_and_wiring():
    new_utils = (TREE / "model" / "utils.py").read_bytes()
    base_utils = (BASE / "model" / "utils.py").read_bytes()
    inserted = b"        random_state = 42,\r\n"
    assert inserted in new_utils
    assert new_utils.replace(inserted, b"") == base_utils
    for name in ("__init__.py", "layers.py", "model.py"):
        assert (TREE / "model" / name).read_bytes() == (BASE / "model" / name).read_bytes()
    assert T.CODEBOOK_SIZE == (256, 256, 256)
    assert T.CODEBOOK_NUM == 3
    assert T.ARM_NAME == "TIGER_2018_graphrecip_v59_l1curv_rq"
    assert T.MOTIF_TARGET.name == "graphrecip_k64_base_coords.npz"
    source = (TREE / "train_rqvae.py").read_text()
    assert "import l1curv as LC" in source
    assert "load_reciprocal_graph" in source
    assert "assert_degree_orthogonal" in source
    assert "gate=True" in source
    assert "apply_l1_curvature(raw_module" in source


@pytest.mark.skipif(
    not all(path.is_file() for path in (BASE_SID, GRAPH)),
    reason="host Phase 1 SID/forward graph are absent; skipped per issue #1139",
)
def test_phase1_l1_and_sid_are_bitwise_under_eta_zero_and_zero_curvature():
    payload = json.loads(BASE_SID.read_text())
    base_full = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    base_l1 = base_full[:, 0]
    graph = LC.load_reciprocal_graph(ROOT)
    edges = LC.forman_edges(graph)
    assert edges["n_edges"] == 3578
    assert edges["uniform_curvature"] is False
    assert abs(float(edges["rho_cut_degree"])) <= 0.3
    assert float(np.mean(np.abs(edges["fhat"]))) == pytest.approx(1.0)
    latents = np.zeros((len(base_l1), 2), dtype=np.float64)
    centroids = np.zeros((256, 2), dtype=np.float64)
    eta0 = LC.assign_l1(latents, centroids, base_l1, edges, eta=0.0)
    assert np.array_equal(eta0["labels"], base_l1)
    zero_edges = dict(edges)
    zero_edges["cut_cost"] = np.zeros_like(edges["cut_cost"])
    zero = LC.assign_l1(latents, centroids, base_l1, zero_edges)
    assert np.array_equal(zero["labels"], base_l1)
    tokens = np.column_stack([base_l1, base_full[:, 1], base_full[:, 2]])
    assert np.array_equal(_extend(tokens, [256, 256, 256]), base_full)
    assert np.array_equal(_extend(np.column_stack([zero["labels"], base_full[:, 1], base_full[:, 2]]),
                                  [256, 256, 256]), base_full)
