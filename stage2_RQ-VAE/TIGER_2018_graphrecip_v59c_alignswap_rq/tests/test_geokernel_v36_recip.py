"""Issue #955: K_geo v36 reproduces the v23 reciprocal kernel shape.

At the recip calibration the anisotropy 0.5159 drives the v20 shell to w=1, so the
weights are 0/0.5/1.0 and the amplitude is tanh(z); alpha is ~7.6e-8, so the
alpha-gated centering is numerically negligible.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/stage2_runtime/contract.py").is_file())
sys.path.insert(0, str(TREE))

import graphrecip as GR  # noqa: E402
import curvdiff_recip as CD  # noqa: E402
import geokernel_v36_recip as K  # noqa: E402

MIXED = np.array([-0.9943333268165588, -0.994149923324585,
                  0.4974428117275238, 0.18547070026397705])
SIGMAS = np.array([3.177485666396396, 1.7358658766724928,
                   0.42852012067859335, 0.49401424002267824])
G_RECIP = 0.46827845433839166


def _undirected_pairs():
    rows = [0, 1, 1, 2, 2, 0, 0, 3, 3, 2, 4, 5, 5, 4]
    cols = [1, 0, 2, 1, 0, 2, 3, 0, 2, 3, 5, 4, 4, 5]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(6, 6))


def _one_way():
    rows = [0, 1, 2, 3]
    cols = [1, 2, 3, 0]
    return sparse.csr_matrix((np.ones(4), (rows, cols)), shape=(4, 4))


def _v20_score(b, s, c):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    alpha = K.asymmetry(c)
    scale = (1 - alpha) * np.quantile(d, .50) + alpha * np.quantile(d, .25)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    w_signed = c / (np.abs(c).sum() + 1e-30)
    w_unsigned = np.abs(c) / (np.abs(c).sum() + 1e-30)
    w = (1 - alpha) * w_signed + alpha * w_unsigned
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    return (K.effective_abs_weight(c) * s_abs
            + K.effective_norm_weight(c) * s_global
            + K.effective_local_weight(c) * s_local)


def test_recip_reproduces_the_v23_weight_regime():
    assert K.effective_abs_weight(MIXED) == 0.0
    assert K.effective_norm_weight(MIXED) == pytest.approx(0.5, abs=0.0)
    assert K.effective_local_weight(MIXED) == pytest.approx(1.0, abs=0.0)
    assert K.score_transition(MIXED) == pytest.approx(1.0, abs=0.0)
    assert K.asymmetry(MIXED) == pytest.approx(7.64905230436034e-08, rel=1e-9)
    assert K.balanced_cap(G_RECIP) == pytest.approx(0.865070039328324, rel=1e-12)


def test_score_matches_the_v20_formula():
    b = np.random.default_rng(12).uniform(.01, 2, (37, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.allclose(K.score(b, s, MIXED), _v20_score(b, s, MIXED), rtol=0, atol=1e-12)


def test_amplitude_is_tanh_z_and_kernel_is_exp_gain_tanh():
    b = np.random.default_rng(5).uniform(.01, 2, (101, 4))
    z = K.score(b, SIGMAS, MIXED)
    assert np.allclose(K.amplitude(z, MIXED, G_RECIP), np.tanh(z), rtol=0, atol=1e-6)
    assert np.allclose(K.kernel_value(b, SIGMAS, MIXED, G_RECIP),
                       np.exp(G_RECIP * np.tanh(z)), rtol=0, atol=1e-6)


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (101, 4))
    for c, g in ((np.zeros(4), G_RECIP), (MIXED, 0.0)):
        assert np.array_equal(K.kernel_value(b, SIGMAS, c, g), np.ones(101)), (c, g)


def test_zero_curvature_end_to_end_matches_k64_build_arrays_bitwise():
    import k64_coords
    g = _undirected_pairs()
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": np.zeros(4), "gain": 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=4)
    plain, _ = k64_coords.build_recip_arrays(g, ids, rank=4)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert not ident["kernel_active"]


def test_k32_and_k64_svd_switch_uses_the_expected_k():
    import k64_coords
    g = _undirected_pairs()
    ids = np.arange(g.shape[0], dtype=np.int64)
    rank = 4
    got64, diag = k64_coords.build_arrays(g, ids, rank=rank)
    plain32 = GR.build_arrays(g, ids, rank=rank)
    expected_k = min(g.shape[0] - 1, max(rank + 8, 2 * rank))
    assert diag["svd_k"] == expected_k
    assert diag["degenerate_rtol"] == 0.01
    assert np.asarray(got64["coords"]).shape == np.asarray(plain32["coords"]).shape
    assert np.asarray(got64["raw"]).shape == (g.shape[0], rank)


def test_kernel_is_positive_and_bounded_by_tanh():
    b = np.random.default_rng(2).uniform(.01, 2, (101, 4))
    for g in (0.05, G_RECIP, 0.9):
        k = K.kernel_value(b, SIGMAS, MIXED, g)
        assert np.isfinite(k).all() and np.all(k > 0)
        assert k.max() <= np.exp(g) + 1e-6
        assert k.min() >= np.exp(-g) - 1e-6


def test_weighted_adjacency_drops_self_loops_and_is_symmetric():
    g = _undirected_pairs().tolil()
    for i in range(g.shape[0]):
        g[i, i] = 0.5
    a = g.tocsr()
    blocks = np.random.default_rng(3).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, MIXED, G_RECIP)
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz


def test_unsorted_csr_is_weighted_in_the_stored_order():
    a = GR.reciprocal_adjacency(_undirected_pairs())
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


def test_reciprocal_topology_differs_from_one_way_edges():
    assert GR.reciprocal_adjacency(_undirected_pairs()).nnz > 0
    assert GR.reciprocal_adjacency(_one_way()).nnz == 0


def test_zero_weight_equivalence():
    a = GR.reciprocal_adjacency(_undirected_pairs())
    blocks = np.random.default_rng(4).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, MIXED, 0.0)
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

    c = torch.tensor([-.3, -.2, .1, .4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (c,), eps=1e-6, atol=1e-4, rtol=1e-3)
    grad = torch.autograd.grad(f(c).sum(), c)[0]
    assert np.isfinite(grad).all() and float(grad.abs().sum()) > 0.0


def test_calibration_is_frozen_and_no_motif_branch_is_registered():
    cal = K.load_calibration()
    assert np.array_equal(cal["curvatures"], MIXED.astype(np.float32).astype(np.float64))
    assert cal["gain"] == 0.0  # Issue #956: forced gain=0 for the k=64 Euclidean baseline
    source = Path(K.__file__).read_text()
    for token in ("np.interp", "UnivariateSpline", "spline", "forman", "ollivier",
                  "ricci", "jaccard", "motif =="):
        assert token not in source, token


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / "stage2_RQ-VAE/_archive/graphcoord/TIGER_2018_graphrecip_rq"
    for rel in ("__init__.py", "layers.py", "model.py"):
        assert (TREE / "model" / rel).read_bytes() == (source / "model" / rel).read_bytes(), rel
    # Issue #1143: only model/utils.py:kmeans gains the deterministic seed.
    inserted = b"        random_state = 42,\r\n"
    new_utils = (TREE / "model" / "utils.py").read_bytes()
    assert inserted in new_utils
    assert new_utils.replace(inserted, b"") == (source / "model" / "utils.py").read_bytes()
