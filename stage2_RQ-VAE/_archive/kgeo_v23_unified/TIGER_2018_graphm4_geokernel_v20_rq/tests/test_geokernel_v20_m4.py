"""Issue #827: K_geo v20 on the undirected graphm4 (de-chorded 4-ring) motif.

Same #826 formula: ``w = clip((std(|c|)/mean(|c|)-0.265)/0.02, 0, 1)`` blends the v18
score/``f_bal`` toward the v9 score/``tanh``. On graphm4 ``a = 0.789`` so ``w = 1``.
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
import graphm4 as GM4  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag as ZD  # noqa: E402
import curvdiff_m4 as CD  # noqa: E402
import geokernel_v20_m4 as K  # noqa: E402

M4 = np.asarray(K.CALIBRATION_CURVATURES)
M3 = np.array([0.591745913028717, 0.5432589650154114,
               0.5109094381332397, 0.3813362121582031])
RECIP = np.array([-0.9943333268165588, -0.994149923324585,
                  0.4974428117275238, 0.18547070026397705])


def _cycle(n=8):
    # Symmetric cycle: the graphm4 builder requires an undirected adjacency.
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


def _score(b, s, c, abs_w, lw, scale):
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    w = c / np.abs(c).sum()
    return (abs_w * (1 - (d / (scale + 1e-12)) ** 2) + 0.5 * (1 - r.mean(axis=1))
            + lw * (w.reshape(1, -1) * (1 - r)).sum(axis=1))


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .1164), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, np.array([.06, .3, .07, .5]), 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(4).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(M4)
    plus = K.kernel_value(b, s, 1e-6 * c, .1164)
    minus = K.kernel_value(b, s, -1e-6 * c, .1164)
    assert np.max(np.abs(plus - 1.0)) < 1e-5
    assert np.max(np.abs(minus - 1.0)) < 1e-5
    assert np.max(np.abs(plus - minus)) < 1e-5


def test_kernel_is_continuous_as_gain_goes_to_zero():
    b = np.random.default_rng(9).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    for g in (1e-8, 1e-6, 1e-4):
        bound = np.exp(g * max(abs(K.ENVELOPE_LO), K.ENVELOPE_HI)) - 1.0
        assert np.max(np.abs(K.kernel_value(b, s, M4, g) - 1.0)) <= 1.001 * bound


def test_curvature_gain_is_continuous_and_vanishes_with_curvature():
    cal = K.load_calibration()
    g = float(cal["gain"])
    assert K.curvature_gain(M4, g) == pytest.approx(g, rel=1e-15)
    assert K.curvature_gain(np.zeros(4), g) == 0.0
    scales = np.linspace(1e-4, 1.0, 50)
    gains = np.array([K.curvature_gain(s * M4, g) for s in scales])
    assert np.all(gains > 0) and np.all(gains <= g + 1e-15)
    assert np.all(np.diff(gains) >= 0)


def test_score_transition_is_parameter_free_and_monotone():
    assert K.score_transition(M3) == 0.0
    assert K.score_transition(M4) == 1.0
    assert K.score_transition(RECIP) == 1.0
    a = [K.anisotropy(c) for c in (M3, RECIP, M4)]
    w = [K.score_transition(c) for c in (M3, RECIP, M4)]
    assert a == sorted(a) and w == sorted(w)
    assert K.TRANSITION_LOW == pytest.approx(0.265) and K.TRANSITION_WIDTH == pytest.approx(0.02)


def test_effective_weights_follow_the_transition():
    assert K.effective_abs_weight(M3) == pytest.approx(2.0, abs=1e-15)
    assert K.effective_local_weight(M3) == pytest.approx(0.2, abs=1e-15)
    assert K.effective_abs_weight(M4) == pytest.approx(0.0, abs=1e-15)
    assert K.effective_local_weight(M4) == pytest.approx(1.0, abs=1e-15)
    assert K.effective_norm_weight(M4) == pytest.approx(0.5, abs=1e-15)


def test_m4_regime_is_the_v9_score_and_tanh():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    cal = K.load_calibration()
    gain = cal["gain"]
    k = K.kernel_value(b, s, M4, gain)
    r = (b / s.reshape(1, -1)) ** 2
    wb = M4 / np.abs(M4).sum()
    z_v9 = 0.5 * (1 - r.mean(axis=1)) + (wb.reshape(1, -1) * (1 - r)).sum(axis=1)
    g_eff = K.curvature_gain(M4, gain)
    expect = np.exp(g_eff * np.tanh(z_v9))
    assert np.allclose(k, expect, rtol=0, atol=1e-10)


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
    a = GM4.square_motif_adjacency(g)
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(4))
    out, weights = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz
    # Stored CSR order is not re-sorted before the weights are applied.
    assert np.array_equal(out.indices, a.indices)


def test_zero_curvature_end_to_end_matches_graphm4_bitwise():
    g = _grid(8)
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GM4.build_arrays(g, ids, rank=8)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident['kernel_weight_all_one']


def test_same_degree_topologies_produce_different_m4_motifs():
    c8 = _cycle(8)
    two = _two_c4()
    assert np.array_equal(np.asarray(c8.sum(axis=1)).ravel(),
                          np.asarray(two.sum(axis=1)).ravel())
    a_c8 = GM4.square_motif_adjacency(c8)
    a_two = GM4.square_motif_adjacency(two)
    assert a_c8.nnz == 0
    assert a_two.nnz > 0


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
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0


def test_real_target_active_and_hash_bound():
    i = K.load_identity()
    t = GC.GraphTarget(i['target_path'])
    assert int(t.valid.sum()) == int(i['valid'])
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert i['amplitude_map'] == 'curvature_adaptive_gaussian_regime_tanh_v20'
    assert i['score_transition'] == 1.0
    assert i['score_transition_rule'].startswith('clip((std(|c|)/mean(|c|)-TRANSITION_LOW)')
    assert i['kernel_min'] < 1.0 < i['kernel_max']
    assert 0.0 < i['kernel_min'] < 0.95


def test_kernel_field_recomputes_with_zero_drift():
    i = K.load_identity()
    cal = K.load_calibration()
    graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
    a = GM4.square_motif_adjacency(graph)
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


def test_five_motif_unified_regimes():
    diag = json.loads((ROOT / 'results/research/issue827/DIAGNOSIS.json').read_text())
    assert diag['issue'] == 827
    assert diag['choice'] == 'V20_ON_M4'
    assert diag['arm'] == 'TIGER_2018_graphm4_geokernel_v20_rq'
    m4 = diag['m4']
    assert m4['transition'] == 1.0
    assert m4['kernel_v20']['min'] < 1.0 < m4['kernel_v20']['max']
    assert m4['kernel_v20']['min'] > 0.80
    assert 'procrustes_v20_vs_v11' in m4
    assert 'effective_rank_v20' in m4 and 'effective_rank_v11' in m4
    assert diag['m4']['target']['sha256'] == K.load_identity()['target_sha256']


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
