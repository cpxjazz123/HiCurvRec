"""Issue #1144: v59c aligned, signed, marginal-scale pair-swap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/stage2_runtime/contract.py").is_file())
sys.path.insert(0, str(TREE))
import pairswap as PS  # noqa: E402
import train_rqvae as T  # noqa: E402

BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"


def _graph(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _synthetic_edges():
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    rows = np.asarray([u for u, v in edges], dtype=np.int64)
    cols = np.asarray([v for u, v in edges], dtype=np.int64)
    return {"rows": rows, "cols": cols, "cut_cost": np.ones(len(edges), dtype=np.float64)}


def test_known_small_graph_signed_cost_is_exact():
    graph = _graph([(0, 1), (0, 4), (1, 2), (1, 3), (2, 3)], 5)
    edges = PS.forman_edges(graph)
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
    assert edges["cut_cost"][0] < edges["cut_cost"][2]  # negative curvature is cheap
    assert edges["uniform_curvature"] is False


def test_zero_curvature_and_eta_zero_are_bitwise_identity():
    graph = _graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], 6)
    edges = PS.forman_edges(graph)
    assert edges["uniform_curvature"] is True
    assert np.all(edges["cut_cost"] == 0.0)
    cost = np.zeros((6, 2), dtype=np.float64)
    base = np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int64)
    zero = PS.pair_swap(cost, base, edges, eta=1.0, eval_mask=np.ones(6, dtype=bool))
    assert np.array_equal(zero["labels"], base)
    assert zero["fallback"] == "zero_flow"
    signal = PS.forman_edges(_graph([(0, 1), (0, 4), (1, 2), (1, 3), (2, 3)], 5))
    eta0 = PS.pair_swap(np.zeros((5, 2)), np.asarray([0, 1, 0, 1, 0]), signal,
                        eta=0.0, eval_mask=np.ones(5, dtype=bool))
    assert np.array_equal(eta0["labels"], np.asarray([0, 1, 0, 1, 0]))


def test_pair_swap_is_single_pass_strict_and_deterministic():
    edges = _synthetic_edges()
    cost = np.zeros((6, 2), dtype=np.float64)
    base = np.asarray([0, 0, 1, 0, 1, 1], dtype=np.int64)
    first = PS.pair_swap(cost, base, edges, eta=1.0, eval_mask=np.ones(6, dtype=bool))
    second = PS.pair_swap(cost, base, edges, eta=1.0, eval_mask=np.ones(6, dtype=bool))
    assert np.array_equal(first["labels"], second["labels"])
    assert first["passes"] == 1
    assert first["reassigned_items"] == 2
    assert first["cut_after"] < first["cut_before"]
    assert first["fallback"] is None


def test_gate_bounds_fall_back_to_phase1_labels():
    edges = _synthetic_edges()
    cost = np.zeros((6, 2), dtype=np.float64)
    base = np.asarray([0, 0, 1, 0, 1, 1], dtype=np.int64)
    high = PS.pair_swap(cost, base, edges, eta=1.0, eval_mask=np.ones(6, dtype=bool),
                        gate=True, max_reassign=0.01)
    assert high["fallback"] == "reassignment_upper_bound"
    assert np.array_equal(high["labels"], base)
    low = PS.pair_swap(cost, base, edges, eta=1.0, eval_mask=np.ones(6, dtype=bool),
                       gate=True, min_reassign=0.9)
    assert low["fallback"] == "below_min_reassignment"
    assert np.array_equal(low["labels"], base)


def test_early_split_is_disjoint_and_deterministic():
    first = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
    valid = np.ones(6, dtype=bool)
    fit, evaluate, digest = PS.early_split(first, valid, k=3)
    assert fit.sum() == 3 and evaluate.sum() == 3
    assert not np.any(fit & evaluate)
    fit2, eval2, digest2 = PS.early_split(first, valid, k=3)
    assert np.array_equal(fit, fit2) and np.array_equal(evaluate, eval2)
    assert digest == digest2


def test_fit_centers_uses_only_the_fit_split():
    rng = np.random.default_rng(42)
    latents = rng.normal(size=(10, 3))
    fit = np.zeros(10, dtype=bool); fit[:5] = True
    centers = PS.fit_centers(latents, fit, k=2, seed=42)
    changed = latents.copy(); changed[5:] += 1000.0
    assert np.array_equal(centers, PS.fit_centers(changed, fit, k=2, seed=42))


def test_alignment_recovers_phase1_label_indices():
    phase = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    permutation = [2, 0, 3, 1]
    independent = phase[permutation] + np.asarray([[0.01, 0.0]] * 4)
    aligned, rows = PS.align_centers(independent, phase)
    assert rows == permutation
    assert np.allclose(aligned, phase, atol=0.02)
    points = phase + np.asarray([[0.005, -0.005]] * 4)
    base = np.arange(4, dtype=np.int64)
    nearest = np.argmin(PS.pairwise_sq_distances(points, aligned), axis=1)
    random_rate = 1.0 / 4.0
    assert float(np.mean(nearest == base)) >= 0.9 > random_rate


def test_marginal_eta_is_the_median_delta_ratio():
    edges = {"rows": np.asarray([0, 1], dtype=np.int64),
             "cols": np.asarray([1, 2], dtype=np.int64),
             "cut_cost": np.asarray([1.0, 1.0], dtype=np.float64)}
    cost = np.asarray([[0.0, 2.0], [0.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    base = np.asarray([0, 0, 1], dtype=np.int64)
    mask = np.ones(3, dtype=bool)
    eta, info = PS.derive_eta(cost, base, edges, mask)
    # swap 1<->2: delta_dist = (2-0)+(2-0)=4; delta_cut: neighbor 0 of 1 is +1.
    assert eta == pytest.approx(4.0)
    assert info["dd_samples"] == 1 and info["dcut_samples"] == 1


def test_replace_l1_keeps_l2_l3_bitwise():
    tokens = np.asarray([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.int64)
    labels = np.asarray([7, 8, 9], dtype=np.int64)
    out = PS.replace_l1(tokens, labels)
    assert np.array_equal(out[:, 0], labels)
    assert np.array_equal(out[:, 1:], tokens[:, 1:])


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
    assert T.ARM_NAME == "TIGER_2018_graphrecip_v59c_alignswap_rq"
    assert T.MOTIF_TARGET.name == "graphrecip_k64_base_coords.npz"
    source = (TREE / "train_rqvae.py").read_text()
    for token in ("import pairswap as PS", "apply_l1_pairswap", "align_centers",
                  "assert_degree_orthogonal", "replace_l1", "gate=True"):
        assert token in source
    module = (TREE / "pairswap.py").read_text()
    for token in ("align_centers", "assert_degree_orthogonal", "derive_eta", "replace_l1"):
        assert token in module
    for forbidden in ("MAX_SWEEPS", "ICM", "capacity="):
        assert forbidden not in module


@pytest.mark.skipif(not ROOT.joinpath(*PS.GRAPH_REL).is_file(), reason="host forward graph absent")
def test_host_signed_weight_is_degree_orthogonal():
    graph = PS.load_reciprocal_graph(ROOT)
    edges = PS.forman_edges(graph)
    PS.assert_degree_orthogonal(edges)
    assert edges["n_edges"] == 3578
    assert abs(float(edges["rho_cut_degree"])) <= 0.3
