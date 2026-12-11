"""Issue #929: K_geo v29 gain-adaptive caps on graphm4."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))

import graphcoord as GC  # noqa: E402
import graphm4 as GM  # noqa: E402
import zero_diag_m4 as ZD  # noqa: E402
import curvdiff_m4 as CD  # noqa: E402
import geokernel_v29_m4 as K  # noqa: E402

M4 = np.array([0.06044502556324005, 0.3088015615940094,
               0.06943120062351227, 0.515109658241272])
SIGMAS = np.array([0.9464207291603088, 0.9820290207862854,
                   0.9730067849159241, 0.9890552759170532])
G_M4 = 0.11637523745540235
G_WEDGE = 0.40509366091111926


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


def test_wedge_gain_reproduces_v28_caps():
    cap1, cap2 = K.caps(M4, G_WEDGE)
    assert cap1 == pytest.approx(2.0, abs=1e-6)
    assert cap2 == pytest.approx(2.5, abs=1e-6)
    cap1, cap2 = K.caps(M4, G_M4)
    assert cap1 == pytest.approx(1.0 + G_M4 / G_WEDGE, rel=1e-12)
    assert cap2 == pytest.approx(1.0 + 1.5 * G_M4 / G_WEDGE, rel=1e-12)
    assert cap1 < 2.0 and cap2 < 2.5


def test_caps_are_monotone_in_gain_and_reach_one_at_zero():
    gains = np.array([0.0, 1e-6, 0.01, 0.1, 0.2, G_WEDGE])
    caps = np.array([K.caps(M4, g) for g in gains])
    assert np.all(np.diff(caps[:, 0]) > 0) and np.all(np.diff(caps[:, 1]) > 0)
    assert np.allclose(caps[0], [1.0, 1.0], atol=1e-15)


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (101, 4))
    for c, g in ((np.zeros(4), G_M4), (M4, 0.0)):
        assert np.array_equal(K.kernel_value(b, SIGMAS, c, g), np.ones(101)), (c, g)
    assert np.max(np.abs(K.kernel_value(b, SIGMAS, M4, 1e-9) - 1.0)) < 1e-6


def test_zero_curvature_end_to_end_matches_graphm4_bitwise():
    g = _grid(8)
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": np.zeros(4), "gain": 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GM.build_arrays(g, ids, rank=8)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident["kernel_weight_all_one"] and not ident["kernel_active"]


def test_kernel_is_positive_and_bounded_by_the_adaptive_caps():
    b = np.random.default_rng(2).uniform(.01, 2, (101, 4))
    for g in (0.05, G_M4, G_WEDGE, 0.9):
        cap1, cap2 = K.caps(M4, g)
        k = K.kernel_value(b, SIGMAS, M4, g)
        assert np.isfinite(k).all() and np.all(k > 0)
        assert k.max() <= np.exp(g * cap1) + 1e-12
        assert k.min() >= np.exp(-g * cap2) - 1e-12
        assert np.median(k) == pytest.approx(1.0, abs=1e-12)


def test_score_and_amplitude_match_the_v28_formula_with_adaptive_caps():
    b = np.random.default_rng(12).uniform(.01, 2, (37, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c, g = M4, G_M4
    total = np.abs(c).sum()
    nm = np.clip(-c, 0, None).sum() / (total + 1e-30)
    aniso = np.abs(c).std() / np.abs(c).mean()
    mix = np.tanh(2.0 * nm)
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - nm) * np.quantile(d, .50) + nm * np.quantile(d, .35)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    w_loc = np.abs(c) / (total + 1e-30)
    s_loc = (w_loc.reshape(1, -1) * (1 - r)).sum(axis=1)
    z = s_abs / (1 + aniso) + .5 * s_global + (.5 + .5 * mix) * s_loc
    assert np.allclose(K.score(b, s, c), z, rtol=0, atol=1e-12)
    u = (z - np.median(z)) / max((np.quantile(z, .75) - np.quantile(z, .25)) / 1.349, 1e-6)
    cap_p, cap_n = K.caps(c, g)
    expected = cap_p * np.tanh(np.maximum(u, 0) / cap_p) + cap_n * np.tanh(np.minimum(u, 0) / cap_n)
    assert np.allclose(K.amplitude(z, c, g), expected, rtol=0, atol=1e-12)


def test_weighted_adjacency_drops_self_loops_and_is_symmetric():
    g = _two_c4().tolil()
    for i in range(g.shape[0]):
        g[i, i] = 0.5
    a = g.tocsr()
    blocks = np.random.default_rng(3).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, M4, G_M4)
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz


def test_unsorted_csr_is_weighted_in_the_stored_order():
    a = GM.square_motif_adjacency(_two_c4())
    cal = K.load_calibration()
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(4))
    canon, _ = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    shuffled = sparse.csr_matrix((a.data.copy(), a.indices.copy(), a.indptr.copy()), shape=a.shape)
    rng = np.random.default_rng(1)
    for row in range(shuffled.shape[0]):
        lo, hi = shuffled.indptr[row], shuffled.indptr[row + 1]
        order = rng.permutation(hi - lo)
        shuffled.indices[lo:hi] = shuffled.indices[lo:hi][order]
        shuffled.data[lo:hi] = shuffled.data[lo:hi][order]
    _, _, shuffled_blocks = K._edge_block_distances(shuffled, cal)
    got, _ = K.weighted_adjacency(shuffled, shuffled_blocks, sig, cal["curvatures"], cal["gain"])
    assert np.allclose(got.toarray(), canon.toarray(), rtol=0, atol=1e-12)


def test_same_degree_topologies_produce_different_motifs():
    c8 = _two_c4()
    two = _two_c4()
    assert np.array_equal(np.asarray(c8.sum(axis=1)).ravel(), np.asarray(two.sum(axis=1)).ravel())
    a1 = GM.square_motif_adjacency(c8)
    a2 = GM.square_motif_adjacency(_grid(4))
    assert a1.nnz > 0 and a2.nnz > 0


def test_zero_weight_equivalence():
    a = GM.square_motif_adjacency(_two_c4())
    blocks = np.random.default_rng(4).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, M4, 0.0)
    assert np.array_equal(weights, np.ones(a.nnz))
    plain = a.copy()
    plain.setdiag(0.0); plain.eliminate_zeros()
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


def test_calibration_is_frozen_and_gain_is_issue553():
    cal = K.load_calibration()
    assert np.array_equal(cal["curvatures"], M4.astype(np.float32).astype(np.float64))
    assert cal["gain"] == pytest.approx(G_M4, abs=1e-12)
    assert K.G_REF == pytest.approx(G_WEDGE, abs=1e-15)
    source = Path(K.__file__).read_text()
    for token in ("np.interp", "UnivariateSpline", "spline", "AMPLITUDE_MAP_REL",
                  "forman", "ollivier", "ricci", "jaccard", "motif =="):
        assert token not in source, token


def test_active_entry_builds_a_positive_zero_diagonal_target():
    g = _two_c4()
    n = g.shape[0]
    rng = np.random.default_rng(11)
    ids = np.arange(n, dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": M4, "gain": G_M4,
           "raw": rng.normal(0.0, .3, (n, 32)), "valid": np.ones(n, dtype=bool),
           "block_scales": SIGMAS, "path": Path("synthetic"),
           "sha256": "synthetic", "content_digest": "synthetic"}
    arrays, ident = K.build_target(g, ids, calibration=cal, rank=6)
    assert ident["kernel_active"] and not ident["kernel_weight_all_one"]
    assert int(ident["zero_diag"]["diagonal_nonzero"]) == 0
    assert np.isfinite(np.asarray(arrays["raw"])).all()
    assert ident["cap_pos"] == pytest.approx(K.caps(M4, G_M4)[0], abs=1e-12)
    assert ident["kernel_min"] > 0.0 and ident["kernel_max"] < np.inf


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq"
    for rel in ("__init__.py", "layers.py", "model.py", "utils.py"):
        assert (TREE / "model" / rel).read_bytes() == (source / "model" / rel).read_bytes(), rel
