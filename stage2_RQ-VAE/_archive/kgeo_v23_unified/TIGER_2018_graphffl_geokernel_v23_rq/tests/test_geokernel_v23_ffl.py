"""Issue #826: K_geo v23 on the directed graphffl motif.

v18 formula plus a curvature-anisotropy transition on the score composition and the
balanced amplitude:
``w = clip((a - TRANSITION_LOW)/TRANSITION_WIDTH, 0, 1)``, ``a = std(|c|)/mean(|c|)``,
``z = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local``,
``amp_bal = (1-gate)[(1-w) f_bal + w tanh(z)] + gate tanh(z)``.
At ``w=1`` this is the v9 composition and ``tanh``; at ``w=0`` it is v18.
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
import geokernel_v23_ffl as K  # noqa: E402

ALL_POSITIVE = np.asarray(K.CALIBRATION_CURVATURES)
M3 = np.array([0.591745913028717, 0.5432589650154114,
               0.5109094381332397, 0.3813362121582031])
WEDGE = np.array([-0.31871452927589417, 0.6222178339958191,
                  0.6609480381011963, 0.6450862288475037])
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


def test_score_transition_is_parameter_free_and_monotone():
    # The sharp frontier gate: 0 at m3/wedge, 1 at ffl/m4/recip.
    assert K.score_transition(M3) == 0.0
    assert K.score_transition(WEDGE) == 0.0
    assert K.score_transition(ALL_POSITIVE) == 1.0
    assert K.score_transition(RECIP) == 1.0
    a = [K.anisotropy(c) for c in (M3, WEDGE, ALL_POSITIVE, RECIP)]
    w = [K.score_transition(c) for c in (M3, WEDGE, ALL_POSITIVE, RECIP)]
    assert a == sorted(a) and w == sorted(w)
    expect = min(1.0, max(0.0, (K.anisotropy(ALL_POSITIVE) - K.TRANSITION_LOW)
                      / K.TRANSITION_WIDTH))
    assert K.score_transition(ALL_POSITIVE) == pytest.approx(expect, rel=1e-15)


def test_effective_weights_follow_the_transition():
    gate_m3 = K.signed_local_gate(K.negative_mass(M3) / K.ASYMMETRY_REF)
    w_m3 = K.score_transition(M3)
    assert w_m3 == 0.0
    assert K.effective_abs_weight(M3) == pytest.approx(2.0 * (1 - gate_m3), abs=1e-15)
    assert K.effective_local_weight(M3) == pytest.approx(
        0.2 + 0.8 * gate_m3, abs=1e-15)
    w_ffl = K.score_transition(ALL_POSITIVE)
    assert w_ffl == 1.0
    assert K.effective_abs_weight(ALL_POSITIVE) == pytest.approx(0.0, abs=1e-15)
    assert K.effective_local_weight(ALL_POSITIVE) == pytest.approx(1.0, abs=1e-15)
    # Reciprocal: gate~1 so the weights are already v9; the transition is invariant.
    assert K.effective_abs_weight(RECIP) == pytest.approx(0.0, abs=1e-6)
    assert K.effective_local_weight(RECIP) == pytest.approx(1.0, abs=1e-6)
    for c in (M3, WEDGE, ALL_POSITIVE, RECIP):
        assert K.effective_norm_weight(c) == pytest.approx(0.5, abs=1e-15)


def test_ffl_regime_is_the_transitioned_score_and_tanh():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    gain = .19803
    k = K.kernel_value(b, s, ALL_POSITIVE, gain)
    w = K.score_transition(ALL_POSITIVE)
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = float(np.quantile(d, .5))
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    wb = ALL_POSITIVE / np.abs(ALL_POSITIVE).sum()
    s_local = (wb.reshape(1, -1) * (1 - r)).sum(axis=1)
    z = 2.0 * (1 - w) * s_abs + 0.5 * s_global + (0.2 * (1 - w) + w) * s_local
    zb = z - float(np.quantile(z, 0.5))
    rs = max(float((np.quantile(zb, .75) - np.quantile(zb, .25)) / 1.349), 1e-6)
    u = zb / rs
    cap = K.WEDGE_GAIN_REF / gain
    f_bal = cap * u / (cap + np.abs(u))
    expect = np.exp(K.curvature_gain(ALL_POSITIVE, gain) *
                    ((1 - w) * f_bal + w * np.tanh(z)))
    assert np.allclose(k, expect, rtol=0, atol=1e-10)


def test_recip_regime_is_the_v9_kernel():
    b = np.random.default_rng(3).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    gain = .3
    assert K.score_transition(RECIP) == 1.0
    k = K.kernel_value(b, s, RECIP, gain)
    r = (b / s.reshape(1, -1)) ** 2
    wb = RECIP / np.abs(RECIP).sum()
    z_v9 = 0.5 * (1 - r.mean(axis=1)) + (wb.reshape(1, -1) * (1 - r)).sum(axis=1)
    g_eff = gain * min(1.0, np.linalg.norm(RECIP) / K.CURVATURE_REFERENCE_NORM)
    assert np.max(np.abs(k - np.exp(g_eff * np.tanh(z_v9)))) < 1e-6


def test_asymmetric_regime_still_uses_the_frozen_envelope():
    z = np.linspace(-3, 3, 41)
    gain = .405
    amp = K.amplitude(z, WEDGE, gain)
    m = np.clip(-0.2781295756934051 + 0.26995379986688933 * z,
                -4.513937995365573, 0.505098691380538)
    assert np.allclose(amp, m, rtol=0, atol=1e-12)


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


def test_same_degree_topologies_produce_different_ffl_motifs():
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
    assert i['amplitude_map'] == 'curvature_adaptive_gaussian_regime_tanh_v20'
    assert i['score_transition_rule'].startswith('clip((std(|c|)/mean(|c|)-TRANSITION_LOW)')
    assert i['score_transition'] == 1.0
    assert i['norm_weight_rule'] == 'constant 0.5 on every regime'
    assert i['negative_mass'] == 0.0 and i['asymmetry'] == 0.0
    assert i['kernel_min'] < 1.0 < i['kernel_max']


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


def test_constants_are_the_documented_v20_mechanism():
    assert K.ASYMMETRY_REF == pytest.approx(0.14184212840073654, abs=1e-15)
    assert K.WEDGE_GAIN_REF == pytest.approx(0.40509366091111926, abs=1e-15)
    assert K.ABS_WEIGHT == 2.0 and K.LOCAL_WEIGHT == 0.2 and K.NORM_WEIGHT == 0.5
    assert K.TRANSITION_LOW == pytest.approx(0.265) and K.TRANSITION_WIDTH == pytest.approx(0.02)
    assert not hasattr(K, "DECAY_CAP")


def test_no_motif_branch_and_no_lookup():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline", "motif =="):
        assert token not in source, token
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


def test_five_motif_unified_regimes():
    diag = json.loads((ROOT / 'results/research/issue846/DIAGNOSIS.json').read_text())
    assert diag['schema'] == 'genrec.issue846.diagnosis/1'
    assert diag['choice'] == 'V23_FFL_ALPHA_ZERO_PORT'
    ffl = diag['ffl']
    assert ffl['alpha'] == 0.0
    assert ffl['score_transition'] == 1.0
    assert ffl['target']['sha256'] == K.load_identity()['target_sha256']
    assert diag['comparison']['procrustes_v23_vs_v20'] < 1e-6
    assert diag['comparison']['procrustes_v23_vs_v9'] < 1e-6
    assert diag['comparison']['procrustes_v23_vs_v18'] < 0.1


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel


def test_mixed_curvature_matches_v23_m3_kernel():
    """Regression for #847: alpha>0 must use the v23 blended local block weights.

    With the same blocks/sigmas/curvatures/gain, the fixed ffl score/amplitude must agree with
    geokernel_v23_m3 to <1e-12.
    """
    import sys as _sys
    from pathlib import Path as _Path
    m3_tree = _Path(__file__).resolve().parents[2] / "TIGER_2018_graphm3_geokernel_v23_rq"
    _sys.path.insert(0, str(m3_tree))
    import geokernel_v23_m3 as M3K  # noqa: E402
    rng = np.random.default_rng(11)
    b = rng.uniform(.01, 2, (128, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([-.12, .55, .48, .37])  # 0 < alpha < 1
    assert 0.0 < K.asymmetry(c) < 1.0
    gain = 0.23
    # The score (and therefore the alpha-blended local block weights) is identical.
    assert np.max(np.abs(K.score(b, s, c) - M3K.score(b, s, c))) == 0.0
    # kernel_value also carries the per-motif curvature reference norm binding; compare the
    # formula under one common reference (the binding itself is part of the calibration contract).
    original = K.CURVATURE_REFERENCE_NORM
    try:
        K.CURVATURE_REFERENCE_NORM = M3K.CURVATURE_REFERENCE_NORM
        assert np.max(np.abs(K.kernel_value(b, s, c, gain) -
                             M3K.kernel_value(b, s, c, gain))) < 1e-12
    finally:
        K.CURVATURE_REFERENCE_NORM = original
