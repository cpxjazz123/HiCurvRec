"""Issue #919: K_geo v32 signed curvature-exponential kernel tests."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))

import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag_v32 as ZD  # noqa: E402
import curvdiff_v32 as CD  # noqa: E402
import geokernel_v32_wedge as K  # noqa: E402

WEDGE = np.array([-0.31871452927589417, 0.6222178339958191,
                  0.6609480381011963, 0.6450862288475037])
POSITIVE = np.array([0.31, 0.62, 0.66, 0.65])
SIGMAS = np.array([0.8212732672691345, 0.9956994652748108,
                   0.996338427066803, 0.9960859417915344])


def _cycle(n=8):
    rows = list(range(n)) + [(i + 1) % n for i in range(n)]
    cols = [(i + 1) % n for i in range(n)] + list(range(n))
    return sparse.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, n))


def _grid(k=8):
    rows, cols = [], []
    for i in range(k):
        for j in range(k):
            u = i * k + j
            if j + 1 < k:
                rows += [u, u + 1]
                cols += [u + 1, u]
            if i + 1 < k:
                rows += [u, u + k]
                cols += [u + k, u]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(k * k, k * k))


def _two_c4():
    rows = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4]
    cols = [1, 0, 2, 1, 3, 2, 0, 3, 5, 4, 6, 5, 7, 6, 4, 7]
    return sparse.csr_matrix((np.ones(16), (rows, cols)), shape=(8, 8))


def test_kernel_matches_the_frozen_formula():
    b = np.random.default_rng(1).uniform(.01, 2, (53, 4))
    c = WEDGE
    g = 0.40509366091111926
    w = np.abs(c) / (np.abs(c).sum() + 1e-30)
    phi = np.exp(-((b / SIGMAS.reshape(1, -1)) ** 2))
    s = (w.reshape(1, -1) * np.sign(c).reshape(1, -1) * phi).sum(axis=1)
    expected = np.exp(g * np.clip(s, -1.0, 1.0))
    assert np.allclose(K.signed_score(b, SIGMAS, c), s, rtol=0, atol=1e-14)
    assert np.allclose(K.kernel_value(b, SIGMAS, c, g), expected, rtol=0, atol=1e-14)


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (101, 4))
    for c, g in ((np.zeros(4), .40509366091111926), (WEDGE, 0.0)):
        k = K.kernel_value(b, SIGMAS, c, g)
        assert np.array_equal(k, np.ones(101)), (c, g)
    assert np.max(np.abs(K.kernel_value(b, SIGMAS, np.zeros(4), .4) - 1.0)) < 1e-12


def test_zero_curvature_end_to_end_matches_graphwedge_bitwise():
    g = _grid(8)
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": np.zeros(4), "gain": 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GW.build_arrays(g, ids, rank=8)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident["kernel_weight_all_one"] and not ident["kernel_active"]


def test_negative_curvature_contracts_and_positive_amplifies():
    b = np.zeros((5, 4))
    b[:, 0] = np.array([0.0, .05, .2, .5, 2.0])
    for k in range(1, 4):
        b[:, k] = 3.0  # phi_k -> 0, so only block 0 contributes
    g = 0.40509366091111926
    neg = np.array([-1.0, 0.0, 0.0, 0.0])
    pos = np.array([1.0, 0.0, 0.0, 0.0])
    k_neg = K.kernel_value(b, SIGMAS, neg, g)
    k_pos = K.kernel_value(b, SIGMAS, pos, g)
    assert np.all(k_neg <= 1.0) and k_neg[0] < 1.0
    assert np.all(k_pos >= 1.0) and k_pos[0] > 1.0
    assert np.all(np.diff(k_neg) >= 0) and np.all(np.diff(k_pos) <= 0)


def test_mixed_sign_curvatures_land_on_both_sides():
    b = np.zeros((2, 4))
    b[0, :] = 0.0      # both signs maximal
    b[1, :] = 10.0     # both vanish -> 1
    k = K.kernel_value(b, SIGMAS, WEDGE, 0.40509366091111926)
    assert k[0] > 1.0 and k[1] == pytest.approx(1.0, abs=1e-12)


def test_kernel_is_positive_and_bounded():
    rng = np.random.default_rng(2)
    b = rng.uniform(0.0, 50.0, (503, 4))
    c = rng.normal(0, 1, 4)
    for g in (0.1, 0.405, 3.0):
        k = K.kernel_value(b, SIGMAS, c, g)
        assert np.isfinite(k).all() and np.all(k > 0)
        assert k.max() <= np.exp(g) + 1e-12
        assert k.min() >= np.exp(-g) - 1e-12


def test_weighted_adjacency_drops_self_loops_and_is_symmetric():
    g = _two_c4().tolil()
    for i in range(g.shape[0]):
        g[i, i] = 0.5
    a = g.tocsr()
    blocks = np.random.default_rng(3).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, WEDGE, .3)
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz


def test_unsorted_csr_is_weighted_in_the_stored_order():
    a = GW.motif_matrix(_two_c4())[0]
    cal = K.load_calibration()
    _, _, blocks = K._edge_block_distances(a, cal)
    canon, _ = K.weighted_adjacency(a, blocks, cal["block_scales"], cal["curvatures"], cal["gain"])
    shuffled = sparse.csr_matrix((a.data.copy(), a.indices.copy(), a.indptr.copy()),
                                 shape=a.shape)
    rng = np.random.default_rng(1)
    for row in range(shuffled.shape[0]):
        lo, hi = shuffled.indptr[row], shuffled.indptr[row + 1]
        order = rng.permutation(hi - lo)
        shuffled.indices[lo:hi] = shuffled.indices[lo:hi][order]
        shuffled.data[lo:hi] = shuffled.data[lo:hi][order]
    _, _, shuffled_blocks = K._edge_block_distances(shuffled, cal)
    got, _ = K.weighted_adjacency(shuffled, shuffled_blocks, cal["block_scales"],
                                  cal["curvatures"], cal["gain"])
    assert np.allclose(got.toarray(), canon.toarray(), rtol=0, atol=1e-12)


def test_same_degree_topologies_produce_different_wedge_motifs():
    c8, two = _cycle(8), _two_c4()
    assert np.array_equal(np.asarray(c8.sum(axis=1)).ravel(),
                          np.asarray(two.sum(axis=1)).ravel())
    a_c8 = GW.motif_matrix(c8)[0]
    a_two = GW.motif_matrix(two)[0]
    assert a_c8.nnz > 0 and a_two.nnz > 0
    assert not (np.array_equal(a_c8.indptr, a_two.indptr)
                and np.array_equal(a_c8.indices, a_two.indices))


def test_zero_weight_equivalence():
    a = GW.motif_matrix(_two_c4())[0]
    blocks = np.random.default_rng(4).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, WEDGE, 0.0)
    assert np.array_equal(weights, np.ones(a.nnz))
    plain = a.copy()
    plain.setdiag(0.0)
    plain.eliminate_zeros()
    plain = ((plain + plain.T) * 0.5).tocsr()
    assert np.allclose(out.toarray(), plain.toarray(), rtol=0, atol=0)


def test_curvature_gradient_is_nonzero_and_gradcheck_passes():
    gen = torch.Generator().manual_seed(7)
    yu = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    yv = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    scales = torch.ones(4, dtype=torch.float64)

    def f(c):
        return CD.manifold_distance(yu, yv, c, scales)

    c = torch.tensor([.3, .2, .1, .4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (c,), eps=1e-6, atol=1e-4, rtol=1e-3)
    grad = torch.autograd.grad(f(c).sum(), c)[0]
    assert np.isfinite(grad).all() and float(grad.abs().sum()) > 0.0


def test_calibration_is_frozen_and_not_graph_derived():
    cal = K.load_calibration()
    assert np.array_equal(cal["curvatures"], WEDGE.astype(np.float32).astype(np.float64))
    assert K._sha256(cal["path"]) == "287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57"
    assert cal["gain"] == pytest.approx(0.40509366091111926, abs=1e-12)
    source = Path(K.__file__).read_text()
    for token in ("np.interp", "UnivariateSpline", "spline", "AMPLITUDE_MAP_REL",
                  "forman", "ollivier", "ricci", "jaccard", "motif =="):
        assert token not in source, token


def test_active_entry_builds_a_positive_zero_diagonal_target():
    g = _two_c4()
    n = g.shape[0]
    rng = np.random.default_rng(11)
    ids = np.arange(n, dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": WEDGE, "gain": .3,
           "raw": rng.normal(0.0, .3, (n, 32)), "valid": np.ones(n, dtype=bool),
           "block_scales": SIGMAS, "path": Path("synthetic"),
           "sha256": "synthetic", "content_digest": "synthetic"}
    arrays, ident = K.build_target(g, ids, calibration=cal, rank=6)
    assert ident["kernel_active"] and not ident["kernel_weight_all_one"]
    assert int(ident["zero_diag"]["diagonal_nonzero"]) == 0
    assert np.isfinite(np.asarray(arrays["raw"])).all()
    assert np.asarray(arrays["coords"]).shape[0] == n
    assert ident["kernel_min"] > 0.0 and ident["kernel_max"] < np.inf
    assert ident["kernel_bound_hi"] == pytest.approx(np.exp(.3), rel=1e-12)
    assert ident["kernel_bound_lo"] == pytest.approx(np.exp(-.3), rel=1e-12)


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"
    for rel in ("__init__.py", "layers.py", "model.py", "utils.py"):
        assert (TREE / "model" / rel).read_bytes() == (source / "model" / rel).read_bytes(), rel
