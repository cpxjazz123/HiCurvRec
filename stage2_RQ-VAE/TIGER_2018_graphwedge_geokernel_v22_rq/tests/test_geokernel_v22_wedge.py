"""Issue #830: K_geo v22 on the undirected graphwedge (mixed-sign) motif."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / 'tools/research/stage2/contract.py').is_file())
sys.path.insert(0, str(TREE))

import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag as ZD  # noqa: E402
import curvdiff_mixed as CD  # noqa: E402
import geokernel_v22_wedge as K  # noqa: E402

WEDGE = np.array([-0.31871452927589417, 0.6222178339958191,
                  0.6609480381011963, 0.6450862288475037])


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
                rows += [u, u + 1]; cols += [u + 1, u]
            if i + 1 < k:
                rows += [u, u + k]; cols += [u + k, u]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(k * k, k * k))


def _two_c4():
    rows = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4]
    cols = [1, 0, 2, 1, 3, 2, 0, 3, 5, 4, 6, 5, 7, 6, 4, 7]
    return sparse.csr_matrix((np.ones(16), (rows, cols)), shape=(8, 8))


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .1164), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, WEDGE, 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(3).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    eps = 1e-9
    for direction in (WEDGE, -WEDGE):
        at = K.kernel_value(b, s, direction * eps, .40509366091111926)
        zero = K.kernel_value(b, s, np.zeros(4), .40509366091111926)
        assert np.allclose(at, zero, rtol=0, atol=1e-6)


def test_kernel_is_continuous_as_gain_goes_to_zero():
    b = np.random.default_rng(4).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    zero = K.kernel_value(b, s, WEDGE, 0.0)
    assert np.array_equal(zero, np.ones(50))
    near = K.kernel_value(b, s, WEDGE, 1e-12)
    assert np.allclose(near, 1.0, rtol=0, atol=1e-9)


def test_v22_wedge_regime_is_exactly_the_v11_unsigned_score():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    cal = K.load_calibration()
    gain = cal["gain"]
    k = K.kernel_value(b, s, WEDGE, gain)
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = float(np.quantile(d, .25))
    wb = np.abs(WEDGE) / np.abs(WEDGE).sum()  # v11: unsigned block weights
    z = (2.0 * (1 - (d / (scale + 1e-12)) ** 2) + 0.5 * (1 - r.mean(axis=1))
         + 0.2 * (wb.reshape(1, -1) * (1 - r)).sum(axis=1))
    m = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * z, K.ENVELOPE_LO, K.ENVELOPE_HI)
    g_eff = K.curvature_gain(WEDGE, gain)
    assert np.allclose(k, np.exp(g_eff * m), rtol=0, atol=1e-10)


def test_v22_alpha_zero_regime_keeps_the_v20_signed_score():
    m4 = np.array([0.06044502556324005, 0.3088015615940094,
                   0.06943120062351227, 0.515109658241272])
    blocks = np.random.default_rng(9).uniform(.01, 2, (50, 4))
    sig = np.array([1., 1.1, .9, 1.2])
    assert K.asymmetry(m4) == 0.0
    signed = K.score(blocks, sig, m4)
    r = (blocks / sig.reshape(1, -1)) ** 2
    wb = m4 / np.abs(m4).sum()
    # m4 anisotropy 0.789 -> w=1: the v20 regime is 0.5*s_global + 1.0*s_local_signed.
    expected = 0.5 * (1 - r.mean(axis=1)) + (wb.reshape(1, -1) * (1 - r)).sum(axis=1)
    assert np.allclose(signed, expected, rtol=0, atol=1e-12)


def test_v22_target_matches_the_frozen_v11_target():
    i = K.load_identity()
    a = np.load(i["target_path"])
    b = np.load(ROOT / "results/research/issue785/graphwedge_geokernel_v11_coords.npz")
    assert np.array_equal(np.asarray(a["valid"]), np.asarray(b["valid"]))
    assert np.array_equal(np.asarray(a["item_ids"]), np.asarray(b["item_ids"]))
    assert np.max(np.abs(np.asarray(a["raw"], np.float64) -
                         np.asarray(b["raw"], np.float64))) < 1e-6
    assert np.max(np.abs(np.asarray(a["coords"], np.float64) -
                         np.asarray(b["coords"], np.float64))) < 1e-5


def test_effective_weights_follow_the_regime():
    assert K.score_transition(WEDGE) == 0.0
    assert K.asymmetry(WEDGE) == 1.0
    assert K.effective_abs_weight(WEDGE) == 2.0
    assert K.effective_norm_weight(WEDGE) == 0.5
    assert K.effective_local_weight(WEDGE) == 0.2
    i = K.load_identity()
    assert i["amplitude_map"] == "curvature_adaptive_gaussian_regime_tanh_v20"
    assert i["asymmetry"] == 1.0


def test_mixed_curvature_is_positive_and_bounded():
    b = np.random.default_rng(2).uniform(.01, 2, (200, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([-.2, .3, .07, .5])
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    g_eff = K.curvature_gain(c, gain)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.all(k <= np.exp(g_eff * K.ENVELOPE_HI) + 1e-12)
    assert np.all(k >= np.exp(g_eff * K.ENVELOPE_LO) - 1e-12)


def test_weighted_adjacency_is_zero_diagonal_and_symmetric():
    g = _two_c4()
    cal = K.load_calibration()
    a = GW.motif_matrix(g)[0]
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(4))
    out, weights = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz
    assert np.array_equal(out.indices, a.indices)


def test_unsorted_csr_is_canonicalised_before_weighting():
    g = _two_c4().tocsr()
    cal = K.load_calibration()
    a = GW.motif_matrix(g)[0]
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(4))
    canon, _ = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    # Permute the stored indices inside every row; the canonicaliser must recover
    # the same weights in the same sorted order.
    shuffled = sparse.csr_matrix((a.data.copy(), a.indices.copy(), a.indptr.copy()),
                                 shape=a.shape)
    rng = np.random.default_rng(1)
    for row in range(shuffled.shape[0]):
        lo, hi = shuffled.indptr[row], shuffled.indptr[row + 1]
        order = rng.permutation(hi - lo)
        shuffled.indices[lo:hi] = shuffled.indices[lo:hi][order]
        shuffled.data[lo:hi] = shuffled.data[lo:hi][order]
    _, _, shuffled_blocks = K._edge_block_distances(shuffled, cal)
    got, _ = K.weighted_adjacency(shuffled, shuffled_blocks, sig, cal["curvatures"], cal["gain"])
    assert np.allclose(got.toarray(), canon.toarray(), rtol=0, atol=1e-12)


def test_zero_curvature_end_to_end_matches_graphwedge_bitwise():
    g = _grid(8)
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GW.build_arrays(g, ids, rank=8)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident['kernel_weight_all_one']


def test_same_degree_topologies_produce_different_wedge_motifs():
    c8 = _cycle(8)
    two = _two_c4()
    assert np.array_equal(np.asarray(c8.sum(axis=1)).ravel(),
                          np.asarray(two.sum(axis=1)).ravel())
    a_c8 = GW.motif_matrix(c8)[0]
    a_two = GW.motif_matrix(two)[0]
    assert a_c8.nnz > 0 and a_two.nnz > 0
    assert not (np.array_equal(a_c8.indptr, a_two.indptr)
                and np.array_equal(a_c8.indices, a_two.indices))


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


def test_real_target_active_and_hash_bound():
    i = K.load_identity()
    t = GW.WedgeTarget(i['target_path'])
    assert int(t.valid.sum()) == int(i['valid'])
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert i['amplitude_map'] == 'curvature_adaptive_gaussian_regime_tanh_v20'
    assert i['asymmetry'] == 1.0
    assert i['score_transition'] == 0.0
    assert i['kernel_min'] < 1.0 < i['kernel_max']
    assert 0.15 < i['kernel_min'] < 0.95


def test_kernel_field_recomputes_with_zero_drift():
    i = K.load_identity()
    cal = K.load_calibration()
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = K._edge_block_distances(a, cal)
    sigmas = np.array(i['sigmas'])
    weights = K.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    assert weights.min() == pytest.approx(i['kernel_min'], abs=1e-12)
    assert weights.max() == pytest.approx(i['kernel_max'], abs=1e-12)
    assert weights.mean() == pytest.approx(i['kernel_mean'], abs=1e-12)
    assert float((weights > 1).mean()) == pytest.approx(i['enhanced_share'], abs=1e-12)


def test_no_motif_branch_and_no_lookup():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline", "motif =="):
        assert token not in source, token
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


def test_five_motif_diagnosis_and_queue_match():
    diag = json.loads((ROOT / 'results/research/issue834/DIAGNOSIS.json').read_text())
    assert diag['schema'] == 'genrec.issue834.diagnosis/1'
    assert diag['choice'] == 'V22_RECOVERS_V11_LOCAL_SIGN'
    m = diag['wedge']
    assert abs(m['anisotropy'] - 0.25097945796983356) < 1e-12
    assert m['transition'] == 0.0
    assert m['kernel_v22']['min'] < 1.0 < m['kernel_v22']['max']
    assert m['target']['sha256'] == K.load_identity()['target_sha256']
    assert diag['comparison']['procrustes_v22_vs_v11'] < 1e-6
    assert diag['comparison']['procrustes_v22_vs_579'] > 0.4
    assert 0.0 < diag['comparison']['procrustes_v21_vs_v11'] < 1.0
    for name in ('m4', 'm3', 'recip', 'ffl'):
        assert diag['five_motif'][name] < 0.05


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
