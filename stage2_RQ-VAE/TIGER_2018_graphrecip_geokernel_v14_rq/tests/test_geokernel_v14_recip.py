"""Issue #802: K_geo v14 on graphrecip: heavy-negative-mass fix and unified analytic kernel.

The regime weight is ``alpha = rho * exp(1 - rho)`` with ``rho = negative_mass / A_ref`` (0 at
all-positive curvature, 1 at the wedge calibration, 0.075 at the reciprocal calibration), and the
balanced branch consumes the median-centred score.  The asymmetric branch keeps the raw score.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import graphrecip as GR  # noqa: E402
import graphcoord as GC  # noqa: E402
import curvdiff_mixed as CD  # noqa: E402
import geokernel_v14_recip as K  # noqa: E402

ALL_POSITIVE = np.array([0.591745913028717, 0.5432589650154114,
                         0.5109094381332397, 0.3813362121582031])


def _random_forward(n=64, p=0.3, seed=5):
    rng = np.random.default_rng(seed)
    m = (rng.random((n, n)) < p).astype(np.float64)
    np.fill_diagonal(m, 0.0)
    return sparse.csr_matrix(m)


def _score(b, s, c, quantile):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = float(np.quantile(d, quantile))
    return (2.0 * (1 - (d / (scale + 1e-12)) ** 2) + 0.5 * (1 - r.mean(axis=1))
            + 0.2 * ((np.abs(c) / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))


def _wedge_like_curvatures():
    """A curvature vector with rho = negative_mass / A_ref exactly 1: P = N (1/A_ref - 1)."""
    x = 0.5
    return np.array([-x, x * (1.0 / K.ASYMMETRY_REF - 1.0), 0.0, 0.0])


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .46), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, np.array([.06, .3, .07, .5]), 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(4).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    plus = K.kernel_value(b, s, 1e-6 * c, .16)
    minus = K.kernel_value(b, s, -1e-6 * c, .16)
    assert np.max(np.abs(plus - 1.0)) < 1e-5
    assert np.max(np.abs(minus - 1.0)) < 1e-5
    assert np.max(np.abs(plus - minus)) < 1e-5


def test_kernel_is_continuous_as_gain_goes_to_zero():
    b = np.random.default_rng(9).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    for g in (1e-8, 1e-6, 1e-4):
        bound = np.exp(g * max(abs(K.ENVELOPE_LO), K.ENVELOPE_HI)) - 1.0
        assert np.max(np.abs(K.kernel_value(b, s, c, g) - 1.0)) <= 1.001 * bound


def test_regime_weight_is_the_v14_curve():
    assert K.asymmetry(np.zeros(4)) == 0.0
    assert K.asymmetry(ALL_POSITIVE) == 0.0
    # rho = 1 at the frozen wedge calibration.
    assert K.asymmetry(_wedge_like_curvatures()) == pytest.approx(1.0, abs=1e-12)
    # rho = 5.2478 at the reciprocal calibration: alpha = rho * e^(1-rho).
    rho = K.negative_mass(np.asarray(K.CALIBRATION_CURVATURES)) / K.ASYMMETRY_REF
    assert K.asymmetry(np.asarray(K.CALIBRATION_CURVATURES)) == pytest.approx(
        rho * np.exp(1.0 - rho), abs=1e-15)
    assert 0.07 < K.asymmetry(np.asarray(K.CALIBRATION_CURVATURES)) < 0.08


def test_regime_weight_is_continuous_under_refinement():
    m3 = ALL_POSITIVE
    mixed = np.asarray(K.CALIBRATION_CURVATURES)
    coarse = np.array([K.asymmetry((1 - x) * m3 + x * mixed) for x in np.linspace(0.0, 1.0, 2001)])
    fine = np.array([K.asymmetry((1 - x) * m3 + x * mixed) for x in np.linspace(0.0, 1.0, 4001)])
    assert coarse[0] == 0.0 and coarse[-1] < 0.1
    assert float(np.max(np.abs(np.diff(fine)))) <= 0.55 * float(np.max(np.abs(np.diff(coarse)))) + 1e-12
    assert coarse.max() == pytest.approx(1.0, abs=1e-3)  # rho = 1 on the interpolation path


def test_balanced_cap_matches_the_wedge_gain():
    for gain in (0.16, 0.25, 0.468):
        assert K.balanced_cap(gain) * gain == pytest.approx(K.WEDGE_GAIN_REF, rel=1e-15)
    with pytest.raises(ValueError):
        K.balanced_cap(0.0)


def test_all_positive_regime_is_the_centred_balanced_kernel():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    gain = .16
    k = K.kernel_value(b, s, ALL_POSITIVE, gain)
    z = _score(b, s, ALL_POSITIVE, 0.5)
    zb = z - float(np.quantile(z, 0.5))
    scale = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    cap = K.WEDGE_GAIN_REF / gain
    g_eff = K.curvature_gain(ALL_POSITIVE, gain)
    expect = np.exp(g_eff * (cap * (zb / scale) / (cap + np.abs(zb / scale))))
    assert np.allclose(k, expect, rtol=0, atol=1e-12)
    assert float((k > 1).mean()) == pytest.approx(0.5, abs=0.15)


def test_asymmetric_regime_is_the_v11_map_on_the_raw_score():
    b = np.random.default_rng(6).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = _wedge_like_curvatures()
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    assert K.asymmetry(c) == pytest.approx(1.0, abs=1e-12)
    z = _score(b, s, c, 0.25)
    m = np.clip(-0.2781295756934051 + 0.26995379986688933 * z, -4.513937995365573, 0.505098691380538)
    g_eff = gain * min(1.0, np.linalg.norm(c) / K.CURVATURE_REFERENCE_NORM)
    assert np.allclose(k, np.exp(g_eff * m), rtol=0, atol=1e-12)


def test_constants_are_the_documented_v14_mechanism():
    assert K.ASYMMETRY_REF == pytest.approx(0.14184212840073654, abs=1e-15)
    assert K.WEDGE_GAIN_REF == pytest.approx(0.40509366091111926, abs=1e-15)
    assert K.ROBUST_SCALE_QUANTILE == 0.75
    assert K.AFFINE_INTERCEPT == pytest.approx(-0.2781295756934051, abs=1e-15)
    assert K.AFFINE_SLOPE == pytest.approx(0.26995379986688933, abs=1e-15)
    assert K.ENVELOPE_LO == pytest.approx(-4.513937995365573, abs=1e-15)
    assert K.ENVELOPE_HI == pytest.approx(0.505098691380538, abs=1e-15)
    assert not hasattr(K, "DECAY_CAP")


def test_no_motif_branch_and_no_lookup():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline", "motif =="):
        assert token not in source, token
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


def test_mixed_curvature_is_positive_and_bounded():
    b = np.random.default_rng(2).uniform(.01, 2, (200, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    g_eff = K.curvature_gain(c, gain)
    cap = K.balanced_cap(gain)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.all(k <= np.exp(g_eff * max(cap, K.ENVELOPE_HI)) + 1e-12)
    assert np.all(k >= np.exp(g_eff * K.ENVELOPE_LO) - 1e-12)


def test_zero_curvature_end_to_end_matches_graphrecip_bitwise():
    g = _random_forward()
    ids = np.arange(g.shape[0], dtype=np.int64)
    assert GR.reciprocal_adjacency(g).nnz > 0
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, _ = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GR.build_arrays(g, ids, rank=8)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key


def test_weighted_adjacency_removes_self_loops_and_stays_symmetric():
    rows = [0, 1, 0, 2]
    cols = [1, 0, 0, 0]
    a = sparse.csr_matrix((np.ones(4), (rows, cols)), shape=(3, 3))
    blocks = np.full((a.nnz, 4), .5)
    out, weights = K.weighted_adjacency(a, blocks, np.ones(4), np.asarray(K.CALIBRATION_CURVATURES), .2)
    assert np.all(out.diagonal() == 0.0)
    assert (out - out.T).nnz == 0
    assert out.nnz == 4 and len(weights) == 4 and np.all(out.data > 0)


def test_reciprocal_motif_keeps_only_bidirectional_edges():
    g = _random_forward(20, 0.4, seed=8)
    a = GR.reciprocal_adjacency(g)
    assert (a - a.T).nnz == 0
    b = (g > 0).astype(np.float64)
    assert a.nnz == int((b.multiply(b.T)).nnz)


def test_curvature_gradient_is_nonzero_and_gradcheck_passes():
    gen = torch.Generator().manual_seed(7)
    yu = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    yv = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    scales = torch.ones(4, dtype=torch.float64)

    def f(c):
        return CD.manifold_distance(yu, yv, c, scales)

    c = torch.tensor([.5, .4, .3, .2], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (c,), eps=1e-6, atol=1e-4, rtol=1e-3)
    grad = torch.autograd.grad(f(c).sum(), c)[0]
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0


def test_real_target_active_and_hash_bound():
    i = K.load_identity()
    t = GR.RecipTarget(i['target_path'])
    assert int(t.valid.sum()) == int(np.asarray(np.load(i['target_path'])['valid'], dtype=bool).sum())
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert np.allclose(np.abs(i['weights']).sum(), 1.0, atol=1e-12)
    assert 0.07 < i['asymmetry'] < 0.08 and i['negative_mass'] > 0.7
    assert i['amplitude_map'] == 'curvature_adaptive_balanced_asymmetric_v14'
    assert 0.5 < i['kernel_min'] < 0.8
    assert 1.2 < i['kernel_max'] < 1.5
    assert i['enhanced_share'] > 0.40 and i['enhanced_share'] < 0.60
    assert i['balanced_cap'] == pytest.approx(K.WEDGE_GAIN_REF / i['gain'], rel=1e-12)
    assert i['robust_scale'] > 0.0 and np.isfinite(i['z_median'])


def test_kernel_field_recomputes_with_zero_drift():
    i = K.load_identity()
    cal = K.load_calibration()
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    a = GR.reciprocal_adjacency(forward)
    _, _, blocks = K._edge_block_distances(a, cal)
    sigmas = np.array(i['sigmas'])
    weights = K.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    assert weights.min() == pytest.approx(i['kernel_min'], abs=1e-12)
    assert weights.max() == pytest.approx(i['kernel_max'], abs=1e-12)
    assert weights.mean() == pytest.approx(i['kernel_mean'], abs=1e-12)
    assert float((weights > 1).mean()) == pytest.approx(i['enhanced_share'], abs=1e-12)


def test_weighted_adjacency_keeps_the_stored_entry_order():
    indptr = np.array([0, 2, 3, 3], dtype=np.int32)
    indices = np.array([2, 1, 0], dtype=np.int32)
    data = np.ones(3, dtype=np.float64)
    a = sparse.csr_matrix((data, indices, indptr), shape=(3, 3))
    a.has_sorted_indices = False
    blocks = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]])
    curvatures = np.asarray(K.CALIBRATION_CURVATURES)
    out, weights = K.weighted_adjacency(a, blocks, np.ones(4), curvatures, .2)
    expect = K.kernel_value(blocks, np.ones(4), curvatures, .2)
    assert np.array_equal(weights, expect)
    assert float(out[0, 2]) == pytest.approx(0.5 * expect[0], rel=1e-12)
    assert float(out[0, 1]) == pytest.approx(0.5 * (expect[1] + expect[2]), rel=1e-12)


def test_cross_motif_diagnosis_keeps_wedge_and_m3_and_frees_recip():
    diag = json.loads((ROOT / 'results/research/issue802/DIAGNOSIS.json').read_text())
    wedge = diag['arms']['graphwedge']
    m3 = diag['arms']['graphm3']
    recip = diag['arms']['graphrecip']
    assert wedge['procrustes_v14_vs_v11']['residual_frobenius'] < 0.05
    assert m3['procrustes_v14_vs_v13']['residual_frobenius'] < 0.05
    assert 0.4 < recip['kernel_v14']['enhanced_share'] < 0.6
    assert recip['kernel_v14']['median_abs_log_deviation'] < recip['kernel_v13']['median_abs_log_deviation']
    assert recip['kernel_v14']['median_abs_log_deviation'] < 0.20
    assert recip['procrustes_v14_vs_v13']['residual_frobenius'] > 0.03


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
