"""Issue #823: K_geo v19 on the directed graphffl motif.

Same zero-hand-tuned formula as #815/#818, with the balanced branch made asymmetric:
the positive side keeps ``cap = WEDGE_GAIN_REF/g`` and the negative side is limited by
the parameter-free rule ``cap_neg = sqrt(cap)``. On the all-positive FFL curvatures
``alpha = 0, gate = 0``.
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
import graphffl as GF  # noqa: E402
import graphcoord as GC  # noqa: E402
import curvdiff_ffl as CD  # noqa: E402
import geokernel_v19_ffl as K  # noqa: E402

ALL_POSITIVE = np.asarray(K.CALIBRATION_CURVATURES)
WEDGE_LIKE = np.array([-0.5, 0.5 * (1.0 / K.ASYMMETRY_REF - 1.0), 0.0, 0.0])
RECIP = np.array([-0.9943333268165588, -0.994149923324585,
                  0.4974428117275238, 0.18547070026397705])


def _directed(edges, n):
    rows = [a for a, b in edges]
    cols = [b for a, b in edges]
    return sparse.csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n))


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


def _ffl_graph(n=64):
    rows, cols = [], []
    for i in range(n):
        for d in (1, 2, 3):
            j = (i + d) % n
            rows.append(i)
            cols.append(j)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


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


def test_gate_and_weights_match_the_reference_and_ffl_limits():
    assert K.signed_local_gate(0.0) == 0.0
    assert K.signed_local_gate(1.0) == 0.0
    assert K.signed_local_gate(5.2478) == pytest.approx(1.0, abs=1e-7)
    assert K.effective_abs_weight(ALL_POSITIVE) == pytest.approx(2.0, abs=1e-15)
    assert K.effective_abs_weight(WEDGE_LIKE) == pytest.approx(2.0, abs=1e-15)
    assert K.effective_abs_weight(RECIP) == pytest.approx(0.0, abs=1e-6)
    assert K.effective_norm_weight(ALL_POSITIVE) == pytest.approx(0.5, abs=1e-15)
    assert K.effective_norm_weight(RECIP) == pytest.approx(0.5, abs=1e-15)
    assert K.effective_local_weight(ALL_POSITIVE) == pytest.approx(0.2, abs=1e-15)
    assert K.effective_local_weight(RECIP) == pytest.approx(1.0, abs=1e-6)
    # FFL curvatures are all positive: the regime is the natural v13 branch.
    assert K.negative_mass(ALL_POSITIVE) == 0.0
    assert K.asymmetry(ALL_POSITIVE) == 0.0
    assert K.signed_local_gate(0.0) == 0.0


def test_signed_weights_equal_absolute_on_all_positive_manifolds():
    signed = K.signed_block_weights(ALL_POSITIVE)
    absolute = np.abs(ALL_POSITIVE) / np.abs(ALL_POSITIVE).sum()
    assert np.array_equal(signed, absolute)
    mixed = K.signed_block_weights(RECIP)
    assert np.any(mixed < 0) and np.any(mixed > 0)


def test_regime_weight_is_the_gaussian_curve():
    assert K.asymmetry(np.zeros(4)) == 0.0
    assert K.asymmetry(ALL_POSITIVE) == 0.0
    assert K.asymmetry(WEDGE_LIKE) == pytest.approx(1.0, abs=1e-12)
    rho = K.negative_mass(RECIP) / K.ASYMMETRY_REF
    assert K.asymmetry(RECIP) == pytest.approx(rho * np.exp(-(rho - 1.0) ** 2), abs=1e-15)
    assert K.asymmetry(RECIP) < 1e-6


def test_balanced_cap_matches_the_wedge_gain():
    for gain in (0.116, 0.160, 0.198, 0.468):
        assert K.balanced_cap(gain) * gain == pytest.approx(K.WEDGE_GAIN_REF, rel=1e-15)
    with pytest.raises(ValueError):
        K.balanced_cap(0.0)


def test_ffl_regime_is_the_blended_balanced_shape():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    gain = .198
    k = K.kernel_value(b, s, ALL_POSITIVE, gain)
    z = _score(b, s, ALL_POSITIVE, 2.0, 0.2, _blend_scale(b, s, ALL_POSITIVE))
    zb = z - float(np.quantile(z, 0.5))
    scale = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    u = zb / scale
    cap = K.WEDGE_GAIN_REF / gain
    beta = K.balanced_blend(ALL_POSITIVE)
    f_bal = cap * u / (cap + np.abs(u))
    f_blend = (1 - beta) * f_bal + beta * np.tanh(z)
    expect = np.exp(K.curvature_gain(ALL_POSITIVE, gain) * f_blend)
    assert np.allclose(k, expect, rtol=0, atol=1e-12)
    assert beta == pytest.approx(K.anisotropy(ALL_POSITIVE) ** 2, rel=1e-15)
    assert 0.0 < beta < 0.2


def test_anisotropy_blend_is_parameter_free():
    a_ffl = K.anisotropy(ALL_POSITIVE)
    a_m3 = K.anisotropy(np.array([0.591745913028717, 0.5432589650154114,
                                  0.5109094381332397, 0.3813362121582031]))
    assert K.balanced_blend(ALL_POSITIVE) == pytest.approx(a_ffl ** 2, rel=1e-15)
    assert K.balanced_blend(ALL_POSITIVE) > K.balanced_blend(
        np.array([0.591745913028717, 0.5432589650154114,
                  0.5109094381332397, 0.3813362121582031]))
    assert 0.084 < K.balanced_blend(ALL_POSITIVE) < 0.086
    gain = .19803
    cap = K.WEDGE_GAIN_REF / gain
    beta = K.balanced_blend(ALL_POSITIVE)
    b = np.random.default_rng(11).uniform(.01, 2.0, (400, 4))
    s = np.array([1., 1.1, .9, 1.2])
    k = K.kernel_value(b, s, ALL_POSITIVE, gain)
    sat = (1 - beta) * cap + beta * 1.0
    assert k.max() <= np.exp(K.curvature_gain(ALL_POSITIVE, gain) * sat) + 1e-12
    assert k.min() >= np.exp(-K.curvature_gain(ALL_POSITIVE, gain) * sat) - 1e-12
    # The blend only lifts the low end slightly; the strong repair is infeasible
    # without breaking the m3 fidelity (see DIAGNOSIS.md). This random batch has a
    # shallower tail than the real target (K_min 0.6977 is checked there).
    assert k.min() > 0.75


def test_ffl_score_is_the_documented_all_positive_sum():
    b = np.random.default_rng(6).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = ALL_POSITIVE
    z = K.score(b, s, c)
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    w = c / np.abs(c).sum()
    expect = (2.0 * (1 - (d / float(np.quantile(d, .5))) ** 2)
              + 0.5 * (1 - r.mean(axis=1))
              + 0.2 * (w.reshape(1, -1) * (1 - r)).sum(axis=1))
    # The production guards (1e-12 in the joint scale/distance, 1e-30 in the block
    # weight sum) make the algebraic identity exact only to ~3e-12 (measured);
    # atol=1e-10 keeps the documented-sum claim while tolerating those epsilons.
    assert np.allclose(z, expect, rtol=0, atol=1e-10)


def test_asymmetric_regime_is_the_v11_map_on_the_raw_score():
    b = np.random.default_rng(6).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = WEDGE_LIKE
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
    c = RECIP
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    assert K.effective_norm_weight(c) == pytest.approx(0.5, abs=1e-15)
    z = K.score(b, s, c)
    r = (b / s.reshape(1, -1)) ** 2
    w = c / np.abs(c).sum()
    v9 = 0.5 * (1 - r.mean(axis=1)) + (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    assert np.max(np.abs(z - v9)) < 1e-6
    gate = K.signed_local_gate(K.negative_mass(c) / K.ASYMMETRY_REF)
    assert gate == pytest.approx(1.0, abs=1e-6)
    g_eff = gain * min(1.0, np.linalg.norm(c) / K.CURVATURE_REFERENCE_NORM)
    assert np.max(np.abs(k - np.exp(g_eff * np.tanh(z)))) < 1e-6


def test_zero_curvature_end_to_end_matches_graphffl_bitwise():
    g = _ffl_graph(64)
    ids = np.arange(64, dtype=np.int64)
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GF.build_arrays(g, ids, rank=8)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident['directed'] and ident['kernel_weight_all_one']


def test_directed_adjacency_keeps_asymmetry_and_drops_self_loops():
    g = _ffl_graph(32)
    cal = K.load_calibration()
    w = GF.ffl_adjacency(g)[1]
    out, weights, sigmas, asym = K.directed_kernel_adjacency(g, cal)
    assert int(out.diagonal().sum()) == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert asym == int((out - out.T).nnz) > 0
    assert len(weights) == w.nnz
    assert np.all(np.diff(out.indptr) >= 0)


def test_directed_adjacency_keeps_the_stored_entry_order():
    g = _ffl_graph(48)
    cal = K.load_calibration()
    w = GF.ffl_adjacency(g)[1]
    rows, cols, blocks = K._directed_edge_distances(w, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(4))
    expect = K.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    out, weights, got_sigmas, asym = K.directed_kernel_adjacency(g, cal)
    assert np.array_equal(out.indptr, w.indptr)
    assert np.array_equal(out.indices, w.indices)
    assert np.array_equal(weights, expect)
    assert np.array_equal(out.data, w.data * expect)
    assert tuple(got_sigmas) == sigmas


def test_unsorted_csr_reweighting_keeps_entries_aligned():
    # Row 0 stores (0,2) before (0,1): the order is deliberately not canonical.
    indptr = np.array([0, 2, 3, 3], dtype=np.int32)
    indices = np.array([2, 1, 0], dtype=np.int32)
    data = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    w = sparse.csr_matrix((data, indices, indptr), shape=(3, 3))
    w.has_sorted_indices = False
    weights = np.array([10.0, 20.0, 30.0])
    out = K.apply_kernel(w, weights)
    assert np.array_equal(out.indptr, w.indptr)
    assert np.array_equal(out.indices, w.indices)
    assert np.array_equal(out.data, w.data * weights)
    # Stored order is (0,2),(0,1),(1,0): each entry keeps its own weight.
    assert float(out[0, 2]) == 1.0 * 10.0
    assert float(out[0, 1]) == 2.0 * 20.0
    assert float(out[1, 0]) == 3.0 * 30.0


def test_same_degree_topologies_produce_different_ffl_motifs():
    # Identical per-node (in,out) degree sequence; only the transitive triangle differs.
    g1 = _directed([(0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 2), (2, 3)], 5)
    g2 = _directed([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (2, 0)], 5)
    assert np.array_equal(np.asarray(g1.sum(axis=1)).ravel(), np.asarray(g2.sum(axis=1)).ravel())
    assert np.array_equal(np.asarray(g1.sum(axis=0)).ravel(), np.asarray(g2.sum(axis=0)).ravel())
    w1 = GF.ffl_adjacency(g1)[1]
    w2 = GF.ffl_adjacency(g2)[1]
    assert w1.nnz != w2.nnz
    cal = K.load_calibration()
    out1, weights1, _, _ = K.directed_kernel_adjacency(g1, cal)
    out2, weights2, _, _ = K.directed_kernel_adjacency(g2, cal)
    assert out1.nnz != out2.nnz
    assert len(weights1) != len(weights2)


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
    t = GF.FFLTarget(i['target_path'])
    assert int(t.valid.sum()) == int(i['valid']) == 6883
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert i['directed'] and i['asymmetric_edges'] > 0
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert i['amplitude_map'] == 'curvature_adaptive_gaussian_regime_tanh_v19'
    assert i['balanced_blend_rule'].startswith('clip((std(|c|)/mean(|c|))^2')
    assert 0.084 < i['balanced_blend'] < 0.086
    assert 0.28 < i['anisotropy'] < 0.30
    assert i['asymmetry_rule'].startswith('rho*exp(-(rho-1)^2)')
    assert i['norm_weight_rule'] == 'constant 0.5 on every regime'
    assert i['abs_weight_effective'] == pytest.approx(2.0, abs=1e-15)
    assert i['norm_weight_effective'] == pytest.approx(0.5, abs=1e-15)
    assert i['local_weight_effective'] == pytest.approx(0.2, abs=1e-15)
    assert i['negative_mass'] == 0.0 and i['asymmetry'] == 0.0
    assert 0.696 < i['kernel_min'] < 0.699
    assert 1.181 < i['kernel_max'] < 1.183
    assert 0.495 < i['enhanced_share'] < 0.497


def test_kernel_field_recomputes_with_zero_drift():
    i = K.load_identity()
    cal = K.load_calibration()
    forward = GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL))
    w = GF.ffl_adjacency(forward)[1]
    _, _, blocks = K._directed_edge_distances(w, cal)
    sigmas = np.array(i['sigmas'])
    weights = K.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    assert weights.min() == pytest.approx(i['kernel_min'], abs=1e-12)
    assert weights.max() == pytest.approx(i['kernel_max'], abs=1e-12)
    assert weights.mean() == pytest.approx(i['kernel_mean'], abs=1e-12)
    assert float((weights > 1).mean()) == pytest.approx(i['enhanced_share'], abs=1e-12)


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


def test_five_motif_unified_regimes():
    diag = json.loads((ROOT / 'results/research/issue823/DIAGNOSIS.json').read_text())
    assert diag['issue'] == 823
    assert diag['choice'] == 'ANISOTROPY_BLEND_FRONTIER'
    assert diag['balanced_blend_rule'].startswith('clip((std(|c|)/mean(|c|))^2')
    arms = diag['arms']
    assert set(arms) == {'graphwedge', 'graphm3', 'graphm4', 'graphrecip', 'graphffl'}
    assert arms['graphwedge']['procrustes']['residual_frobenius'] < 0.05
    assert arms['graphm3']['procrustes']['residual_frobenius'] < 0.05
    assert arms['graphm4']['procrustes']['residual_frobenius'] < 0.05
    assert arms['graphrecip']['procrustes_v19_vs_v18_818']['residual_frobenius'] < 0.05
    ffl = arms['graphffl']
    assert ffl['procrustes_v19_vs_v9_774']['residual_frobenius'] < \
        ffl['procrustes_v18_vs_v9_774']['residual_frobenius']
    # The strong low-end repair is infeasible under the m3 fidelity constraint:
    # v19 only shaves the Procrustes gap and keeps K_min close to v18.
    assert ffl['kernel_v19']['min'] == pytest.approx(0.6976633358103211, abs=1e-9)
    assert ffl['kernel_v9']['min'] == pytest.approx(0.8203449261891588, abs=1e-9)
    assert ffl['kernel_v19']['min'] < 0.75
    assert ffl['target']['sha256'] == K.load_identity()['target_sha256']


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
