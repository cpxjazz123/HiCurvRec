"""Issue #815: K_geo v18 on graphrecip: Gaussian regime weight and constant 0.5 s_global.

``alpha(rho)=rho exp(-(rho-1)^2)`` (7.6e-8 at the reciprocal calibration),
``norm_weight=0.5`` on every regime, and the v16 gate-selected amplitude
``(1-gate) f_bal + gate tanh(z)``.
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
import geokernel_v18_recip as K  # noqa: E402

ALL_POSITIVE = np.array([0.591745913028717, 0.5432589650154114,
                         0.5109094381332397, 0.3813362121582031])


def _random_forward(n=64, p=0.3, seed=5):
    rng = np.random.default_rng(seed)
    m = (rng.random((n, n)) < p).astype(np.float64)
    np.fill_diagonal(m, 0.0)
    return sparse.csr_matrix(m)


def _score(b, s, c, abs_w, lw, scale, norm_w=0.5):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    w = c / np.abs(c).sum()
    return (abs_w * (1 - (d / (scale + 1e-12)) ** 2) + norm_w * (1 - r.mean(axis=1))
            + lw * (w.reshape(1, -1) * (1 - r)).sum(axis=1))


def _blend_scale(b, s, c):
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    alpha = K.asymmetry(c)
    return float((1 - alpha) * np.quantile(d, .5) + alpha * np.quantile(d, .25))


def _wedge_like_curvatures():
    """A curvature vector with rho = negative_mass / A_ref exactly 1 (P = N (1/A_ref - 1))."""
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


def test_gate_and_weights_match_the_reference_and_recip_limits():
    assert K.signed_local_gate(0.0) == 0.0
    assert K.signed_local_gate(1.0) == 0.0
    assert K.signed_local_gate(5.2478) == pytest.approx(1.0, abs=1e-7)
    assert K.effective_abs_weight(ALL_POSITIVE) == pytest.approx(2.0, abs=1e-15)
    assert K.effective_abs_weight(_wedge_like_curvatures()) == pytest.approx(2.0, abs=1e-15)
    assert K.effective_abs_weight(np.asarray(K.CALIBRATION_CURVATURES)) == pytest.approx(0.0, abs=1e-6)
    assert K.effective_norm_weight(ALL_POSITIVE) == pytest.approx(0.5, abs=1e-15)
    assert K.effective_norm_weight(_wedge_like_curvatures()) == pytest.approx(0.5, abs=1e-15)
    assert K.effective_norm_weight(np.asarray(K.CALIBRATION_CURVATURES)) == pytest.approx(0.5, abs=1e-15)
    assert K.effective_local_weight(ALL_POSITIVE) == pytest.approx(0.2, abs=1e-15)
    assert K.effective_local_weight(np.asarray(K.CALIBRATION_CURVATURES)) == pytest.approx(1.0, abs=1e-6)


def test_signed_weights_equal_absolute_on_all_positive_manifolds():
    signed = K.signed_block_weights(ALL_POSITIVE)
    absolute = np.abs(ALL_POSITIVE) / np.abs(ALL_POSITIVE).sum()
    assert np.array_equal(signed, absolute)
    mixed = K.signed_block_weights(np.asarray(K.CALIBRATION_CURVATURES))
    assert np.any(mixed < 0) and np.any(mixed > 0)


def test_regime_weight_is_the_gaussian_curve():
    assert K.asymmetry(np.zeros(4)) == 0.0
    assert K.asymmetry(ALL_POSITIVE) == 0.0
    assert K.asymmetry(_wedge_like_curvatures()) == pytest.approx(1.0, abs=1e-12)
    rho = K.negative_mass(np.asarray(K.CALIBRATION_CURVATURES)) / K.ASYMMETRY_REF
    assert K.asymmetry(np.asarray(K.CALIBRATION_CURVATURES)) == pytest.approx(
        rho * np.exp(-(rho - 1.0) ** 2), abs=1e-15)
    # The residual 7.5% v16 blend is gone (alpha = 7.6e-8 at rho = 5.248).
    assert K.asymmetry(np.asarray(K.CALIBRATION_CURVATURES)) < 1e-6


def test_balanced_cap_matches_the_wedge_gain():
    for gain in (0.16, 0.25, 0.468):
        assert K.balanced_cap(gain) * gain == pytest.approx(K.WEDGE_GAIN_REF, rel=1e-15)
    with pytest.raises(ValueError):
        K.balanced_cap(0.0)


def test_all_positive_regime_keeps_the_v13_shape():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    gain = .16
    k = K.kernel_value(b, s, ALL_POSITIVE, gain)
    z = _score(b, s, ALL_POSITIVE, 2.0, 0.2, _blend_scale(b, s, ALL_POSITIVE))
    zb = z - float(np.quantile(z, 0.5))
    scale = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    cap = K.WEDGE_GAIN_REF / gain
    g_eff = K.curvature_gain(ALL_POSITIVE, gain)
    expect = np.exp(g_eff * (cap * (zb / scale) / (cap + np.abs(zb / scale))))
    assert np.allclose(k, expect, rtol=0, atol=1e-12)


def test_asymmetric_regime_is_the_v11_map_on_the_raw_score():
    b = np.random.default_rng(6).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = _wedge_like_curvatures()
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    assert K.asymmetry(c) == pytest.approx(1.0, abs=1e-12)
    z = _score(b, s, c, 2.0, 0.2, _blend_scale(b, s, c))
    m = np.clip(-0.2781295756934051 + 0.26995379986688933 * z, -4.513937995365573, 0.505098691380538)
    g_eff = gain * min(1.0, np.linalg.norm(c) / K.CURVATURE_REFERENCE_NORM)
    assert np.allclose(k, np.exp(g_eff * m), rtol=0, atol=1e-12)


def test_recip_regime_restores_the_v9_score():
    b = np.random.default_rng(3).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    assert K.effective_norm_weight(c) == pytest.approx(0.5, abs=1e-15)
    z = _score(b, s, c, K.effective_abs_weight(c), K.effective_local_weight(c),
               _blend_scale(b, s, c), norm_w=K.effective_norm_weight(c))
    # At graphrecip z is the v9 score 0.5*s_global + s_local up to the documented
    # residual: alpha = 7.65e-8 leaves abs_weight ~ 2.9e-8 and local_weight = 1 - 1.2e-8,
    # so the deviation is bounded by alpha * max|m| ~ 3.5e-7 -- not exactly zero.
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    w = c / np.abs(c).sum()
    v9 = 0.5 * (1 - r.mean(axis=1)) + (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    assert np.max(np.abs(z - v9)) < 1e-6
    assert np.allclose(z, v9, rtol=0, atol=1e-6)
    gate = K.signed_local_gate(K.negative_mass(c) / K.ASYMMETRY_REF)
    alpha = K.asymmetry(c)
    zb = z - float(np.quantile(z, 0.5))
    scale = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    u = zb / scale
    cap = K.WEDGE_GAIN_REF / gain
    f_bal = cap * u / (cap + np.abs(u))
    amp = (1 - gate) * f_bal + gate * np.tanh(z)
    m = (1 - alpha) * amp + alpha * np.clip(
        -0.2781295756934051 + 0.26995379986688933 * z, -4.513937995365573, 0.505098691380538)
    g_eff = gain * min(1.0, np.linalg.norm(c) / K.CURVATURE_REFERENCE_NORM)
    assert alpha < 1e-6 and abs(float(alpha * m[0])) < 1e-6
    assert np.allclose(k, np.exp(g_eff * m), rtol=0, atol=1e-12)
    # At graphrecip m is tanh(s_local), i.e. the pure #729 contrast, up to the 7.3e-9 gated s_global.
    assert np.max(np.abs(k - np.exp(g_eff * np.tanh(z)))) < 1e-6
    assert np.corrcoef(k, np.exp(g_eff * np.tanh(z)))[0, 1] == pytest.approx(1.0, abs=1e-12)


def test_constants_are_the_documented_v18_mechanism():
    assert K.ASYMMETRY_REF == pytest.approx(0.14184212840073654, abs=1e-15)
    assert K.WEDGE_GAIN_REF == pytest.approx(0.40509366091111926, abs=1e-15)
    assert K.ABS_WEIGHT == 2.0 and K.LOCAL_WEIGHT == 0.2 and K.NORM_WEIGHT == 0.5
    assert not hasattr(K, "DECAY_CAP")


def test_no_motif_branch_and_no_lookup():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline", "motif =="):
        assert token not in source, token
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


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


def test_same_degree_topologies_produce_different_reciprocal_motifs():
    # Both 4-node digraphs are 1-out/1-in regular; only the reciprocal motif differs.
    cycle = sparse.csr_matrix((np.ones(4), ([0, 1, 2, 3], [1, 2, 3, 0])), shape=(4, 4))
    pairs = sparse.csr_matrix((np.ones(4), ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4))
    assert np.array_equal(np.asarray(cycle.sum(axis=1)).ravel(),
                          np.asarray(pairs.sum(axis=1)).ravel())
    assert np.array_equal(np.asarray(cycle.sum(axis=0)).ravel(),
                          np.asarray(pairs.sum(axis=0)).ravel())
    assert GR.reciprocal_adjacency(cycle).nnz == 0
    a = GR.reciprocal_adjacency(pairs)
    assert a.nnz == 4
    blocks = np.tile(np.array([0.2, 1.0, 2.0, 3.0]), (a.nnz, 1))
    out, weights = K.weighted_adjacency(a, blocks, np.ones(4),
                                        np.asarray(K.CALIBRATION_CURVATURES), .2)
    assert out.nnz == 4 and np.all(weights > 0.0)
    assert not np.allclose(weights, 1.0)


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
    assert i['asymmetry'] < 1e-6 and i['negative_mass'] > 0.7
    assert i['amplitude_map'] == 'curvature_adaptive_gaussian_regime_tanh_v18'
    assert i['asymmetry_rule'].startswith('rho*exp(-(rho-1)^2)')
    assert i['local_block_weight_mode'] == 'signed'
    assert i['abs_weight_effective'] == pytest.approx(0.0, abs=1e-6)
    assert i['norm_weight_effective'] == pytest.approx(0.5, abs=1e-15)
    assert i['local_weight_effective'] == pytest.approx(1.0, abs=1e-6)
    assert i['signed_gate'] == pytest.approx(1.0, abs=1e-6)
    assert 0.625 < i['kernel_min'] < 0.627
    assert 1.59 < i['kernel_max'] < 1.60
    assert 0.47 < i['enhanced_share'] < 0.49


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


def test_cross_motif_diagnosis_keeps_references_and_restores_the_v9_target():
    diag = json.loads((ROOT / 'results/research/issue815/DIAGNOSIS.json').read_text())
    assert diag['issue'] == 815 and diag['arm'] == 'TIGER_2018_graphrecip_geokernel_v18_rq'
    assert diag['choice'] == 'RESTORE_CONSTANT_NORM'
    wedge = diag['arms']['graphwedge']
    m3 = diag['arms']['graphm3']
    m4 = diag['arms']['graphm4']
    recip = diag['arms']['graphrecip']
    # The three reference motifs keep the v11/v13 kernels (gate 0 -> the same formula).
    assert wedge['procrustes_v18_vs_v11']['residual_frobenius'] < 0.05
    assert m3['procrustes_v18_vs_v13']['residual_frobenius'] < 0.05
    assert m4['procrustes_v18_vs_v11']['residual_frobenius'] < 0.05
    assert wedge['field_pearson_v18_vs_v11'] > 0.9999
    assert m3['field_pearson_v18_vs_v13'] > 0.999
    assert m4['field_pearson_v18_vs_v11'] > 0.99
    for row in (wedge, m3, m4):
        assert row['alpha'] in (0.0, 1.0)
        assert row['norm_weight_effective'] == pytest.approx(0.5, abs=1e-15)
    # graphrecip: constant 0.5 s_global re-creates the v9 field and target.
    assert recip['field_pearson_v18_vs_v9'] == pytest.approx(1.0, abs=1e-9)
    # Rank correlation is 1 - 1.9e-9 on the real field: a handful of kernel values
    # differ by ~1e-8 from v9 and swap ranks.  The 1e-7 bound keeps the "v9 restored"
    # claim meaningful without demanding bit-identical ranks.
    assert recip['field_spearman_v18_vs_v9'] == pytest.approx(1.0, abs=1e-7)
    assert recip['procrustes_v18_vs_v9']['residual_frobenius'] < 0.01
    assert recip['procrustes_v18_vs_v16']['residual_frobenius'] < 0.01
    assert recip['procrustes_v18_vs_v17']['residual_frobenius'] > 0.3
    assert recip['procrustes_v18_vs_v15']['residual_frobenius'] > 0.3
    assert recip['field_pearson_v18_vs_v17'] > 0.90
    assert 0.47 < recip['kernel_v18']['enhanced_share'] < 0.49
    assert recip['norm_weight_effective'] == pytest.approx(0.5, abs=1e-15)


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
