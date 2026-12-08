"""Issue #791: lookup-free analytic K_geo v11 on the graphm3 (triangle) motif."""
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
import graphm3 as GM3  # noqa: E402
import graphcoord as GC  # noqa: E402
import curvdiff_m3 as CD  # noqa: E402
import geokernel_v11_m3 as K  # noqa: E402


def _triangle_graph(n=6):
    """A clique K_n: every edge carries triangle weight n-2 and every node is valid."""
    return sparse.csr_matrix(np.ones((n, n)) - np.eye(n))


def _cycle(n=64):
    rows = [i for i in range(n)] + [(i + 1) % n for i in range(n)]
    cols = [(i + 1) % n for i in range(n)] + [i for i in range(n)]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _two_triangles():
    return sparse.block_diag([_triangle_graph(3), _triangle_graph(3)], format="csr")


def _hexagon():
    return _cycle(6)


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .5), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, np.array([.06, .3, .07, .5]), 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(4).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.asarray(K.CALIBRATION_CURVATURES)
    plus = K.kernel_value(b, s, 1e-6 * c, .16)
    minus = K.kernel_value(b, s, -1e-6 * c, .16)
    assert np.max(np.abs(plus - minus)) == 0.0
    assert np.max(np.abs(plus - 1.0)) < 1e-5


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
    assert np.all(k[50:] < 0.55) and np.all(k[50:] > 0.40)
    assert float(k[50:].mean()) < float(k[:50].mean()) - 0.40


def _random_graph(n=64, p=0.2, seed=3):
    rng = np.random.default_rng(seed)
    upper = np.triu((rng.random((n, n)) < p).astype(np.float64), 1)
    a = upper + upper.T
    return sparse.csr_matrix(a)


def test_zero_curvature_end_to_end_matches_graphm3_bitwise():
    g = _random_graph()            # triangle-rich, non-degenerate motif spectrum
    ids = np.arange(g.shape[0], dtype=np.int64)
    assert GM3.triangle_adjacency(g).nnz > 0
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, _ = K.build_target(g, ids, calibration=cal, rank=8)
    plain = GM3.build_arrays(g, ids, rank=8)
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
    two = _two_triangles()      # 2-regular within each triangle: every edge is in a triangle
    ring = _hexagon()          # 2-regular: no triangle at all
    assert np.array_equal(np.asarray(two.sum(axis=1)).ravel(),
                          np.asarray(ring.sum(axis=1)).ravel())
    assert GM3.triangle_adjacency(two).nnz == 12   # two directed entries per edge, weight = #common
    assert GM3.triangle_adjacency(ring).nnz == 0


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
    t = GC.GraphTarget(i['target_path'])
    assert int(t.valid.sum()) == int(np.asarray(np.load(i['target_path'])['valid'], dtype=bool).sum())
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert np.allclose(np.abs(i['weights']).sum(), 1.0, atol=1e-12)
    assert i['local_weight'] == 0.2 and i['amplitude_map'] == 'affine_calibrated_envelope'
    assert 0.0 < i['kernel_min'] <= i['kernel_mean'] <= i['kernel_max'] < 1.40


def test_kernel_field_recomputes_with_zero_drift():
    i = K.load_identity()
    cal = K.load_calibration()
    graph = GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL))
    a = GM3.triangle_adjacency(graph)
    _, _, blocks = K._edge_block_distances(a, cal)
    sigmas = np.array(i['sigmas'])
    weights = K.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    assert weights.min() == pytest.approx(i['kernel_min'], abs=1e-12)
    assert weights.max() == pytest.approx(i['kernel_max'], abs=1e-12)
    assert weights.mean() == pytest.approx(i['kernel_mean'], abs=1e-12)
    assert float((weights > 1).mean()) == pytest.approx(i['enhanced_share'], abs=1e-12)


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
