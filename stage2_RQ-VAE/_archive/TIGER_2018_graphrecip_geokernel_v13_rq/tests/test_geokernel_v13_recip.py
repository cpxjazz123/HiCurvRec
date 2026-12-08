"""Issue #799: K_geo v13 on graphrecip (widened balanced branch, unified analytic kernel).

Same formula as graphm3 v13 (#796); only the reciprocal motif and the frozen issue729 mixed-sign
calibration are bound here. At that calibration alpha = 1 (negative mass 0.7444 / A_ref), so the
field is the v11 asymmetric map on the raw score; all-positive curvatures exercise the balanced branch.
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
import geokernel_v13_recip as K  # noqa: E402

ALL_POSITIVE = np.array([0.591745913028717, 0.5432589650154114,
                         0.5109094381332397, 0.3813362121582031])


def _random_graph(n=64, p=0.25, seed=3):
    rng = np.random.default_rng(seed)
    upper = np.triu((rng.random((n, n)) < p).astype(np.float64), 1)
    a = upper + upper.T
    return sparse.csr_matrix(a)


def _random_forward(n=64, p=0.3, seed=5):
    rng = np.random.default_rng(seed)
    m = (rng.random((n, n)) < p).astype(np.float64)
    np.fill_diagonal(m, 0.0)
    return sparse.csr_matrix(m)


def _two_triangles():
    m = np.ones((3, 3)) - np.eye(3)
    return sparse.block_diag([sparse.csr_matrix(m), sparse.csr_matrix(m)], format="csr")


def _score(b, s, c, quantile):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = float(np.quantile(d, quantile))
    return (2.0 * (1 - (d / (scale + 1e-12)) ** 2) + 0.5 * (1 - r.mean(axis=1))
            + 0.2 * ((np.abs(c) / np.abs(c).sum()).reshape(1, -1) * (1 - r)).sum(axis=1))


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
    # Continuity is linear in g: |K - 1| <= exp(g*max|m|) - 1 with m bounded by the v11 envelope.
    for g in (1e-8, 1e-6, 1e-4):
        bound = np.exp(g * max(abs(K.ENVELOPE_LO), K.ENVELOPE_HI)) - 1.0
        assert np.max(np.abs(K.kernel_value(b, s, c, g) - 1.0)) <= 1.001 * bound


def test_regime_weight_is_continuous_and_calibration_is_asymmetric():
    m3 = ALL_POSITIVE
    mixed = np.asarray(K.CALIBRATION_CURVATURES)
    grid = np.linspace(0.0, 1.0, 201)
    alphas = np.array([K.asymmetry((1 - t) * m3 + t * mixed) for t in grid])
    assert alphas[0] == 0.0 and alphas[-1] == 1.0
    assert np.all(np.diff(alphas) > -1e-12)
    # refine the grid: the piecewise-linear kinks at the coordinate zero crossings are finite,
    # so halving the step halves the maximum increment (no discontinuity).
    coarse = float(np.max(np.abs(np.diff(alphas))))
    fine_alphas = np.array([K.asymmetry((1 - t) * m3 + t * mixed)
                            for t in np.linspace(0.0, 1.0, 401)])
    fine = float(np.max(np.abs(np.diff(fine_alphas))))
    assert fine <= 0.55 * coarse + 1e-12
    assert K.asymmetry(mixed) == 1.0


def test_balanced_cap_matches_the_wedge_gain():
    for gain in (0.16, 0.25, 0.468):
        assert K.balanced_cap(gain) * gain == pytest.approx(K.WEDGE_GAIN_REF, rel=1e-15)
    with pytest.raises(ValueError):
        K.balanced_cap(0.0)


def test_all_positive_regime_is_the_widened_balanced_kernel():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    gain = .16
    k = K.kernel_value(b, s, ALL_POSITIVE, gain)
    z = _score(b, s, ALL_POSITIVE, 0.5)
    scale = max(float((np.quantile(z, .75) - np.quantile(z, .25)) / 1.349), 1e-6)
    cap = K.WEDGE_GAIN_REF / gain
    g_eff = K.curvature_gain(ALL_POSITIVE, gain)   # c_ref is the recip calibration norm
    expect = np.exp(g_eff * (cap * (z / scale) / (cap + np.abs(z / scale))))
    assert np.allclose(k, expect, rtol=0, atol=1e-12)
    filled = np.exp(g_eff * cap)
    unit = np.exp(g_eff * (cap * (-1.0) / (cap + 1.0)))
    assert unit < 0.98 * filled


def test_mixed_sign_regime_is_the_v11_asymmetric_kernel():
    b = np.random.default_rng(6).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    assert K.asymmetry(c) == 1.0
    z = _score(b, s, c, 0.25)
    m = np.clip(-0.2781295756934051 + 0.26995379986688933 * z, -4.513937995365573, 0.505098691380538)
    g_eff = gain * min(1.0, np.linalg.norm(c) / K.CURVATURE_REFERENCE_NORM)
    assert np.allclose(k, np.exp(g_eff * m), rtol=0, atol=1e-12)


def test_constants_are_the_documented_v13_mechanism():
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
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.all(k <= np.exp(g_eff * K.ENVELOPE_HI) + 1e-12)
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
    assert i['asymmetry'] == 1.0 and i['negative_mass'] > 0.7
    assert i['amplitude_map'] == 'curvature_adaptive_balanced_asymmetric_widened'
    assert 0.0 < i['kernel_min'] <= i['kernel_mean'] <= i['kernel_max'] < 1.60
    assert i['balanced_cap'] == pytest.approx(K.WEDGE_GAIN_REF / i['gain'], rel=1e-12)
    assert i['robust_scale'] > 0.0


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


def test_diagnosis_reports_alpha_one_and_a_new_damped_field():
    diag = json.loads((ROOT / 'results/research/issue799/DIAGNOSIS.json').read_text())
    row = diag['arms']['graphrecip']
    assert row['alpha'] == 1.0
    # The migrated asymmetric envelope damps where v9's tanh enhanced: a new field, not a copy.
    assert row['kernel_v13']['mean'] < row['kernel_v9']['mean']
    assert row['kernel_v13']['min'] < row['kernel_v9']['min']
    assert row['field_max_abs'] > 0.0


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
