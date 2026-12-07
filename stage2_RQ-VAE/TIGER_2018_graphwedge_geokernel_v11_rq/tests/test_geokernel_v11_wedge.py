"""Issue #785: lookup-free analytic K_geo v11 on the graphwedge motif."""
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
import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag as ZD  # noqa: E402
import curvdiff_mixed as CD  # noqa: E402
import geokernel_v11_wedge as K  # noqa: E402


def _cycle(n=64):
    rows = [i for i in range(n)] + [(i + 1) % n for i in range(n)]
    cols = [(i + 1) % n for i in range(n)] + [i for i in range(n)]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .5), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, np.array([.06, .3, .07, .5]), 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(4).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([.3, -.2, .07, .5])
    plus = K.kernel_value(b, s, 1e-6 * c, .405)
    minus = K.kernel_value(b, s, -1e-6 * c, .405)
    assert np.max(np.abs(plus - minus)) == 0.0          # unsigned weights: exact sign symmetry
    assert np.max(np.abs(plus - 1.0)) < 1e-5            # no jump at c = 0


def test_curvature_gain_is_continuous_and_vanishes_with_curvature():
    c = np.asarray(K.CALIBRATION_CURVATURES)
    g = 0.40509366091111926
    assert K.curvature_gain(c, g) == pytest.approx(g, rel=1e-15)
    assert K.curvature_gain(np.zeros(4), g) == 0.0
    scales = np.linspace(1e-4, 1.0, 50)
    gains = np.array([K.curvature_gain(s * c, g) for s in scales])
    assert np.all(gains > 0) and np.all(gains <= g + 1e-15)
    assert np.all(np.diff(gains) >= 0)


def test_amplitude_map_is_affine_and_clipped_to_envelope():
    u = np.linspace(-20, 20, 2001)
    m = K.amplitude(u)
    assert np.all(m <= K.ENVELOPE_HI + 1e-12) and np.all(m >= K.ENVELOPE_LO - 1e-12)
    core = (u > -14) & (u < 2)
    diff = np.diff(m[core]) / np.diff(u[core])
    assert np.allclose(diff, K.AFFINE_SLOPE, atol=1e-12)
    assert np.allclose(m[core], np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * u[core],
                                        K.ENVELOPE_LO, K.ENVELOPE_HI))


def test_lookup_table_is_absent():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline"):
        assert token not in source
    assert not hasattr(K, "AMPLITUDE_MAP_REL")
    assert K.LOCAL_WEIGHT == 0.2 and K.ABS_WEIGHT == 2.0 and K.NORM_WEIGHT == 0.5


def test_mixed_curvature_is_positive_and_bounded():
    b = np.random.default_rng(2).uniform(.01, 2, (200, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([-.2, .3, .07, .5])
    gain = .4
    k = K.kernel_value(b, s, c, gain)
    g_eff = K.curvature_gain(c, gain)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.all(k <= np.exp(g_eff * K.ENVELOPE_HI) + 1e-12)
    assert np.all(k >= np.exp(g_eff * K.ENVELOPE_LO) - 1e-12)
    assert np.any(k > 1) and np.any(k < 1)


def test_all_positive_curvature_keeps_near_edges_mild():
    s = np.array([1., 1., 1., 1.])
    c = np.array([.3, .3, .2, .2])
    near = np.full((50, 4), .8)          # D_full = 1.6 < q25 = 2.0 -> mild enhancement
    k = K.kernel_value(near, s, c, .405)
    assert np.all(k > 0.9) and np.all(k < 1.25)


def test_far_edges_are_damped_below_half():
    s = np.array([1., 1., 1., 1.])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    far = np.full((50, 4), 3.0)          # D_full = 6.0 -> joint damping at the frozen gain
    k = K.kernel_value(far, s, c, 0.40509366091111926)
    assert np.all(k < 0.50) and np.all(k > 0.10)


def test_zero_curvature_end_to_end_matches_graphwedge_bitwise():
    g = _cycle(64)
    ids = np.arange(64, dtype=np.int64)
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, _ = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GW.build_arrays(g, ids, rank=8)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key


def test_weighted_adjacency_removes_self_loops_and_stays_symmetric():
    rows = [0, 1, 0, 2]
    cols = [1, 0, 0, 0]
    a = sparse.csr_matrix((np.ones(4), (rows, cols)), shape=(3, 3))
    blocks = np.full((a.nnz, 4), .5)
    out, weights = K.weighted_adjacency(a, blocks, np.ones(4), np.array([.1, .2, .3, .4]), .2)
    assert np.all(out.diagonal() == 0.0)
    assert (out - out.T).nnz == 0
    assert out.nnz == 4 and len(weights) == 4 and np.all(out.data > 0)


def test_same_degree_topologies_produce_different_wedge_motifs():
    cycle = _cycle(6)
    tri = sparse.block_diag(
        [sparse.csr_matrix(np.ones((3, 3)) - np.eye(3))] * 2, format='csr')
    assert np.array_equal(np.asarray(cycle.sum(axis=1)).ravel(),
                          np.asarray(tri.sum(axis=1)).ravel())
    assert GW.wedge_adjacency(cycle).nnz == 12
    assert GW.wedge_adjacency(tri).nnz == 0


def test_curvature_gradient_is_nonzero_and_gradcheck_passes():
    gen = torch.Generator().manual_seed(7)
    yu = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    yv = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    scales = torch.ones(4, dtype=torch.float64)

    def f(c):
        return CD.manifold_distance(yu, yv, c, scales)

    c = torch.tensor([-.3, .3, -.2, .4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (c,), eps=1e-6, atol=1e-4, rtol=1e-3)
    grad = torch.autograd.grad(f(c).sum(), c)[0]
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0


def test_real_target_active_and_hash_bound():
    i = K.load_identity()
    t = GW.WedgeTarget(i['target_path'])
    assert int(t.valid.sum()) == 9913
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert np.allclose(np.abs(i['weights']).sum(), 1.0, atol=1e-12)
    assert i['local_weight'] == 0.2 and i['amplitude_map'] == 'affine_calibrated_envelope'


def test_real_target_hits_the_issue_785_marginal_targets():
    i = K.load_identity()
    assert 0.05 <= i['enhanced_share'] <= 0.10
    assert 0.65 <= i['kernel_mean'] <= 0.69
    assert 0.72 <= i['kernel_q50'] <= 0.76
    assert i['kernel_min'] <= 0.17 and i['kernel_max'] >= 1.15


def test_affine_constants_match_the_documented_derivation():
    cand = json.loads((ROOT / 'results/research/issue785/CANDIDATES.json').read_text())
    affine = cand['affine_ls']
    env = cand['env']
    assert K.AFFINE_INTERCEPT == pytest.approx(affine['intercept'], rel=0, abs=1e-12)
    assert K.AFFINE_SLOPE == pytest.approx(affine['slope'], rel=0, abs=1e-12)
    assert K.ENVELOPE_LO == pytest.approx(env['lo'], rel=0, abs=1e-12)
    assert K.ENVELOPE_HI == pytest.approx(env['hi'], rel=0, abs=1e-12)


def test_target_procrustes_is_well_below_the_v10_reference():
    cmp = json.loads((ROOT / 'results/research/issue785/TARGET_COMPARE.json').read_text())
    residual = cmp['procrustes_v11_onto_v5']['residual_frobenius']
    assert residual < 0.15, residual
    assert residual < 0.385 * 0.5
    assert cmp['shared_valid'] == 9913


def test_model_files_byte_identical_to_lineage_baseline():
    lineage = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq'
    baseline = ROOT / 'stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        blob = (TREE / 'model' / rel).read_bytes()
        assert blob == (lineage / 'model' / rel).read_bytes(), rel
        assert blob == (baseline / 'model' / rel).read_bytes(), rel
