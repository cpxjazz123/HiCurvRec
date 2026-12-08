"""Issue #950: K_geo v34 restores the v23 m3 kernel shape on graphm3.

At the m3 calibration the anisotropy is 0.1538, so the v20 shell takes ``w = 0``:
``2.0 s_abs + 0.5 s_global + 0.2 s_local`` and the balanced amplitude
``f_bal = cap*u/(cap+|u|)``.  v23 additionally gates the median centering by the
manifold asymmetry: ``z_bal = z - alpha*q50(z)``; at m3 ``alpha = 0`` this keeps
``z`` uncentred, which is the shape v34 restores.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))

import graphm3 as GM  # noqa: E402
import curvdiff_m3 as CD  # noqa: E402
import geokernel_v34_m3 as K  # noqa: E402

M3 = np.array([0.591745913028717, 0.5432589650154114,
               0.5109094381332397, 0.3813362121582031])
SIGMAS = np.array([0.4207749963815035, 0.36430689174356956,
                   0.35865562373068344, 0.3578291279973031])
G_M3 = 0.16092168717454267
G_WEDGE = 0.40509366091111926


def _grid(k=8):
    rows, cols = [], []
    for i in range(k):
        for j in range(k):
            u = i * k + j
            if j + 1 < k:
                rows += [u, u + 1]; cols += [u + 1, u]
            if i + 1 < k:
                rows += [u, u + k]; cols += [u + k, u]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(k * k, k * k))


def _two_triangles():
    rows = [0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3]
    cols = [1, 0, 2, 1, 0, 2, 4, 3, 5, 4, 3, 5]
    return sparse.csr_matrix((np.ones(12), (rows, cols)), shape=(6, 6))


def _c6():
    rows = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0]
    cols = [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5]
    return sparse.csr_matrix((np.ones(12), (rows, cols)), shape=(6, 6))


def _k6():
    n = 6
    m = np.ones((n, n)) - np.eye(n)
    return sparse.csr_matrix(m)


def _two_c4():
    rows = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4]
    cols = [1, 0, 2, 1, 3, 2, 0, 3, 5, 4, 6, 5, 7, 6, 4, 7]
    return sparse.csr_matrix((np.ones(16), (rows, cols)), shape=(8, 8))


def _v20_score(b, s, c):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    alpha = K.asymmetry(c)
    scale = (1 - alpha) * np.quantile(d, .50) + alpha * np.quantile(d, .25)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    w = c / (np.abs(c).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    return (K.effective_abs_weight(c) * s_abs
            + K.effective_norm_weight(c) * s_global
            + K.effective_local_weight(c) * s_local)


def _v23_amplitude(z, c, g):
    alpha = K.asymmetry(c); gate = K.effective_local_gate(c); w = K.score_transition(c)
    z_bal = z - alpha * float(np.quantile(z, 0.5))
    scale = K.robust_scale(z_bal)
    u = z_bal / scale
    cap = K.balanced_cap(g)
    f_bal = cap * u / (cap + np.abs(u) + 1e-30)
    f_blend = (1 - w) * f_bal + w * np.tanh(z)
    amp_bal = (1 - gate) * f_blend + gate * np.tanh(z)
    m_asym = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * z, K.ENVELOPE_LO, K.ENVELOPE_HI)
    return (1 - alpha) * amp_bal + alpha * m_asym


def test_m3_reproduces_the_v23_weight_regime():
    assert K.effective_abs_weight(M3) == pytest.approx(2.0, abs=1e-15)
    assert K.effective_norm_weight(M3) == pytest.approx(0.5, abs=0.0)
    assert K.effective_local_weight(M3) == pytest.approx(0.2, abs=1e-15)
    assert K.score_transition(M3) == pytest.approx(0.0, abs=0.0)
    assert K.asymmetry(M3) == pytest.approx(0.0, abs=0.0)
    assert K.balanced_cap(G_M3) == pytest.approx(G_WEDGE / G_M3, rel=1e-12)


def test_score_matches_the_v20_formula():
    b = np.random.default_rng(12).uniform(.01, 2, (37, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.allclose(K.score(b, s, M3), _v20_score(b, s, M3), rtol=0, atol=1e-12)


def test_amplitude_is_the_uncentred_balanced_branch():
    b = np.random.default_rng(5).uniform(.01, 2, (101, 4))
    z = K.score(b, SIGMAS, M3)
    assert np.allclose(K.amplitude(z, M3, G_M3), _v23_amplitude(z, M3, G_M3), rtol=0, atol=1e-12)
    centred = _v23_amplitude(z - np.quantile(z, .5), M3, G_M3)
    assert not np.allclose(K.amplitude(z, M3, G_M3), centred)


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (101, 4))
    for c, g in ((np.zeros(4), G_M3), (M3, 0.0)):
        assert np.array_equal(K.kernel_value(b, SIGMAS, c, g), np.ones(101)), (c, g)


def test_zero_curvature_end_to_end_matches_graphm3_bitwise():
    g = _k6()
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": np.zeros(4), "gain": 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=4)
    plain = GM.build_arrays(g, ids, rank=4)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident["kernel_weight_all_one"] and not ident["kernel_active"]


def test_kernel_is_bounded():
    b = np.random.default_rng(2).uniform(.01, 2, (101, 4))
    for g in (0.05, G_M3, G_WEDGE):
        k = K.kernel_value(b, SIGMAS, M3, g)
        cap = K.balanced_cap(g)
        assert np.isfinite(k).all() and np.all(k > 0)
        assert k.max() <= np.exp(g * cap) + 1e-12
        assert k.min() >= np.exp(-g * cap) - 1e-12


def test_weighted_adjacency_drops_self_loops_and_is_symmetric():
    g = _two_c4().tolil()
    for i in range(g.shape[0]):
        g[i, i] = 0.5
    a = g.tocsr()
    blocks = np.random.default_rng(3).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, M3, G_M3)
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz


def test_unsorted_csr_is_weighted_in_the_stored_order():
    a = GM.triangle_adjacency(_k6())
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
    assert GM.triangle_adjacency(_two_triangles()).nnz > 0
    assert GM.triangle_adjacency(_c6()).nnz == 0


def test_zero_weight_equivalence():
    a = GM.triangle_adjacency(_k6())
    blocks = np.random.default_rng(4).uniform(.01, 2, (a.nnz, 4))
    out, weights = K.weighted_adjacency(a, blocks, SIGMAS, M3, 0.0)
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


def test_calibration_is_frozen_and_no_motif_branch_is_registered():
    cal = K.load_calibration()
    assert np.array_equal(cal["curvatures"], M3.astype(np.float32).astype(np.float64))
    assert cal["gain"] == pytest.approx(G_M3, abs=1e-12)
    source = Path(K.__file__).read_text()
    for token in ("np.interp", "UnivariateSpline", "spline", "forman", "ollivier",
                  "ricci", "jaccard", "motif =="):
        assert token not in source, token


def test_active_entry_builds_a_positive_zero_diagonal_target():
    g = _k6()
    n = g.shape[0]
    rng = np.random.default_rng(11)
    ids = np.arange(n, dtype=np.int64)
    cal = {"item_ids": ids, "curvatures": M3, "gain": G_M3,
           "raw": rng.normal(0.0, .3, (n, 32)), "valid": np.ones(n, dtype=bool),
           "block_scales": SIGMAS, "path": Path("synthetic"),
           "sha256": "synthetic", "content_digest": "synthetic"}
    arrays, ident = K.build_target(g, ids, calibration=cal, rank=4)
    assert ident["kernel_active"] and not ident["kernel_weight_all_one"]
    assert int(ident["zero_diag"]["diagonal_nonzero"]) == 0
    assert np.isfinite(np.asarray(arrays["raw"])).all()
    assert ident["kernel_min"] > 0.0 and ident["kernel_max"] < np.inf


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq"
    for rel in ("__init__.py", "layers.py", "model.py", "utils.py"):
        assert (TREE / "model" / rel).read_bytes() == (source / "model" / rel).read_bytes(), rel
