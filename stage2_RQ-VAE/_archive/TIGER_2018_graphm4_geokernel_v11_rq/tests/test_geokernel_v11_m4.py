"""Issue #787: lookup-free analytic K_geo v11 on the graphm4 (de-chorded 4-ring) motif."""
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
import geokernel_v11_m4 as K  # noqa: E402


def _cycle(n=64):
    rows = [i for i in range(n)] + [(i + 1) % n for i in range(n)]
    cols = [(i + 1) % n for i in range(n)] + [i for i in range(n)]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _c4():
    rows = [0, 1, 1, 2, 2, 3, 3, 0]
    cols = [1, 0, 2, 1, 3, 2, 0, 3]
    return sparse.csr_matrix((np.ones(8), (rows, cols)), shape=(4, 4))


def _k4():
    m = np.ones((4, 4)) - np.eye(4)
    return sparse.csr_matrix(m)


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .5), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, np.array([.06, .3, .07, .5]), 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(4).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    plus = K.kernel_value(b, s, 1e-6 * c, .1164)
    minus = K.kernel_value(b, s, -1e-6 * c, .1164)
    assert np.max(np.abs(plus - minus)) == 0.0          # unsigned weights: exact sign symmetry
    assert np.max(np.abs(plus - 1.0)) < 1e-5            # no jump at c = 0


def test_curvature_gain_is_continuous_and_vanishes_with_curvature():
    c = np.asarray(K.CALIBRATION_CURVATURES)
    cal = K.load_calibration()
    g = float(cal["gain"])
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


def test_constants_are_the_issue_specified_v11_mechanism():
    assert K.AFFINE_INTERCEPT == pytest.approx(-0.2781295756934051, abs=1e-15)
    assert K.AFFINE_SLOPE == pytest.approx(0.26995379986688933, abs=1e-15)
    assert K.ENVELOPE_LO == pytest.approx(-4.513937995365573, abs=1e-15)
    assert K.ENVELOPE_HI == pytest.approx(0.505098691380538, abs=1e-15)
    assert K.ABS_WEIGHT == 2.0 and K.NORM_WEIGHT == 0.5 and K.LOCAL_WEIGHT == 0.2


def test_lookup_table_is_absent():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline"):
        assert token not in source
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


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


def test_far_edges_are_damped_relative_to_near_edges():
    cal = K.load_calibration()
    s = np.array([1., 1., 1., 1.])
    near = np.full((50, 4), 0.5)   # D_full = 2.0, equals q25 of the mixed batch
    far = np.full((50, 4), 3.0)    # D_full = 6.0
    k = K.kernel_value(np.vstack([near, far]), s, cal["curvatures"], cal["gain"])
    assert np.all(k[:50] > 0.90)
    assert np.all(k[50:] < 0.65) and np.all(k[50:] > 0.50)
    assert float(k[50:].mean()) < float(k[:50].mean()) - 0.25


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


def test_zero_curvature_end_to_end_matches_graphm4_bitwise():
    g = _grid(8)                      # many chordless 4-rings, non-degenerate motif spectrum
    ids = np.arange(g.shape[0], dtype=np.int64)
    assert GM4.square_motif_adjacency(g).nnz > 0
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, _ = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GM4.build_arrays(g, ids, rank=8)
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


def test_same_degree_topologies_produce_different_motifs():
    two_rings = sparse.block_diag([_c4(), _c4()], format="csr")   # 2-regular, two 4-rings
    eight_ring = _cycle(8)                                        # 2-regular, no 4-ring
    assert np.array_equal(np.asarray(two_rings.sum(axis=1)).ravel(),
                          np.asarray(eight_ring.sum(axis=1)).ravel())
    assert GM4.square_motif_adjacency(two_rings).nnz == 8         # opposite pairs in both C4s
    assert GM4.square_motif_adjacency(eight_ring).nnz == 0


def test_curvature_gradient_is_nonzero_and_gradcheck_passes():
    gen = torch.Generator().manual_seed(7)
    yu = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    yv = torch.randn(3, 32, dtype=torch.float64, generator=gen) * .3
    scales = torch.ones(4, dtype=torch.float64)

    def f(c):
        return CD.manifold_distance(yu, yv, c, scales)

    c = torch.tensor([.1, .3, .07, .5], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (c,), eps=1e-6, atol=1e-4, rtol=1e-3)
    grad = torch.autograd.grad(f(c).sum(), c)[0]
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0


def test_real_target_active_and_hash_bound():
    i = K.load_identity()
    t = GC.GraphTarget(i['target_path'])
    assert int(t.valid.sum()) == int(np.asarray(np.load(i['target_path'])['valid'], dtype=bool).sum())
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert np.allclose(np.abs(i['weights']).sum(), 1.0, atol=1e-12)
    assert i['local_weight'] == 0.2 and i['amplitude_map'] == 'affine_calibrated_envelope'
    assert 0.0 < i['kernel_min'] <= i['kernel_mean'] <= i['kernel_max'] < 1.30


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


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
