"""Issue #843: K_geo v23 on the undirected graphrecip (reciprocal dyad) motif."""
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

import graphrecip as GR  # noqa: E402
import graphcoord as GC  # noqa: E402
import curvdiff_mixed as CD  # noqa: E402
import geokernel_v23_recip as K  # noqa: E402

RECIP = np.array([-0.9943333268165588, -0.994149923324585,
                  0.4974428117275238, 0.18547070026397705])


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


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .1164), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, RECIP, 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(3).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    eps = 1e-9
    for direction in (RECIP, -RECIP):
        at = K.kernel_value(b, s, direction * eps, .46827845433839166)
        zero = K.kernel_value(b, s, np.zeros(4), .46827845433839166)
        assert np.allclose(at, zero, rtol=0, atol=1e-6)


def test_kernel_is_continuous_as_gain_goes_to_zero():
    b = np.random.default_rng(4).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, RECIP, 0.0), np.ones(50))
    assert np.allclose(K.kernel_value(b, s, RECIP, 1e-12), 1.0, rtol=0, atol=1e-9)


def test_recip_regime_is_the_v18_tanh_branch():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    cal = K.load_calibration()
    assert K.asymmetry(RECIP) == pytest.approx(7.64905230436034e-08, abs=1e-12)
    assert K.score_transition(RECIP) == 1.0
    assert K.effective_local_gate(RECIP) == pytest.approx(1.0, abs=1e-6)
    assert K.effective_abs_weight(RECIP) == 0.0
    assert K.effective_local_weight(RECIP) == 1.0
    z = K.score(b, s, RECIP)
    m = K.amplitude(z, RECIP, cal["gain"])
    g_eff = K.curvature_gain(RECIP, cal["gain"])
    assert np.allclose(K.kernel_value(b, s, RECIP, cal["gain"]),
                       np.exp(g_eff * m), rtol=0, atol=1e-12)
    # w=1/gate=1: the amplitude is tanh(z) up to the 7.6e-8 asymmetric correction.
    assert np.allclose(m, np.tanh(z), rtol=0, atol=1e-6)


def test_mixed_curvature_is_positive_and_bounded():
    b = np.random.default_rng(2).uniform(.01, 2, (200, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([-.2, .3, .07, .5])
    gain = .3
    k = K.kernel_value(b, s, c, gain)
    g_eff = K.curvature_gain(c, gain)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.all(k <= np.exp(g_eff * (K.WEDGE_GAIN_REF + 1e-9)) + 1e-9)


def test_weighted_adjacency_is_zero_diagonal_and_symmetric():
    forward = GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL))
    cal = K.load_calibration()
    a = GR.reciprocal_adjacency(forward)
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(4))
    out, weights = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz


def test_zero_curvature_end_to_end_matches_graphrecip_bitwise():
    g = _cycle(12)
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=4)
    plain = GR.build_arrays(g, ids, rank=4)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident['kernel_weight_all_one']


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


def test_v23_target_matches_the_frozen_v18_target():
    i = K.load_identity()
    t = GR.RecipTarget(i['target_path'])
    assert int(t.valid.sum()) == int(i['valid'])
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert i['asymmetry'] == pytest.approx(7.64905230436034e-08, abs=1e-12)
    got = np.load(i['target_path'])
    ref = np.load(ROOT / "results/research/issue815/graphrecip_geokernel_v18_coords.npz")
    assert np.max(np.abs(np.asarray(got['raw'], np.float64) -
                         np.asarray(ref['raw'], np.float64))) < 1e-6
    assert np.max(np.abs(np.asarray(got['coords'], np.float64) -
                         np.asarray(ref['coords'], np.float64))) < 1e-5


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


def test_no_motif_branch_and_no_lookup():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline", "motif =="):
        assert token not in source, token
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


def test_diagnosis_and_migration_match():
    diag = json.loads((ROOT / 'results/research/issue843/DIAGNOSIS.json').read_text())
    assert diag['schema'] == 'genrec.issue843.diagnosis/1'
    assert diag['choice'] == 'V23_RECIP_ALPHA_EPS_PORT'
    m = diag['recip']
    assert m['alpha'] == pytest.approx(7.64905230436034e-08, abs=1e-12)
    assert m['score_transition'] == 1.0
    assert m['gate'] == pytest.approx(1.0, abs=1e-6)
    assert m['target']['sha256'] == K.load_identity()['target_sha256']
    assert diag['comparison']['procrustes_v23_vs_v18'] < 1e-6
    assert diag['comparison']['procrustes_v23_vs_v729'] > 0.5


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
