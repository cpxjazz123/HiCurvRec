"""Issue #780: lookup-free analytic K_geo v10 on the graphwedge motif."""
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
import geokernel_v10_wedge as K  # noqa: E402


def _cycle(n=64):
    rows = [i for i in range(n)] + [(i + 1) % n for i in range(n)]
    cols = [(i + 1) % n for i in range(n)] + [i for i in range(n)]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .5), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, np.array([.06, .3, .07, .5]), 0.0), np.ones(100))


def test_kernel_is_continuous_across_zero_curvature():
    b = np.random.default_rng(4).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    plus = K.kernel_value(b, s, np.array([1e-6, .3, .07, .5]), .12)
    minus = K.kernel_value(b, s, np.array([-1e-6, .3, .07, .5]), .12)
    assert np.max(np.abs(plus - minus)) < 1e-5


def test_mixed_curvature_has_both_branches_and_is_bounded():
    b = np.random.default_rng(2).uniform(.01, 2, (200, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([-.2, .3, .07, .5])
    gain = .2
    k = K.kernel_value(b, s, c, gain)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.any(k > 1) and np.any(k < 1)
    assert np.all(k <= np.exp(gain * K.AMP_POS) + 1e-12)
    assert np.all(k >= np.exp(-gain * K.AMP_NEG) - 1e-12)


def test_amplitude_map_is_asymmetric_and_zero_at_zero():
    m = K.amplitude(np.array([-1e6, -10.0, 0.0, 10.0, 1e6]))
    assert m[2] == pytest.approx(0.0, abs=1e-12)
    assert m[0] == pytest.approx(-K.AMP_NEG, abs=1e-9)
    assert m[4] == pytest.approx(K.AMP_POS, abs=1e-9)
    assert np.all(np.diff(K.amplitude(np.linspace(-20, 20, 1001))) > 0)


def test_lookup_table_is_absent():
    source = Path(K.__file__).read_text()
    assert "amplitude_map.npz" not in source
    assert not hasattr(K, "AMPLITUDE_MAP_REL")
    assert K.AMP_POS == 0.5 and K.AMP_NEG == 4.0 and K.AMP_TAU == 3.0


def test_all_positive_curvature_keeps_near_edges_mild():
    s = np.array([1., 1., 1., 1.])
    c = np.array([.3, .3, .2, .2])
    near = np.full((50, 4), .8)          # D_full = 1.6 < q25 = 2.0 -> mild enhancement
    k = K.kernel_value(near, s, c, .405)
    assert np.all(k > 0.95) and np.all(k < 1.20)
    assert float(k.mean()) > 0.98


def test_far_edges_are_damped_below_v9_floor():
    s = np.array([1., 1., 1., 1.])
    c = np.array([-.2, .3, .07, .5])
    near = np.full((50, 4), 1.0)         # D_full = 2.0, q25 of the mixed sample
    far = np.full((50, 4), 3.0)          # D_full = 6.0 -> strong joint damping
    k = K.kernel_value(np.vstack([near, far]), s, c, .405)
    assert np.all(k[:50] > 0.95)
    assert np.all(k[50:] < 0.30) and np.all(k[50:] > 0.15)
    assert float(k[50:].mean()) < np.exp(-.405)  # below the v9 symmetric floor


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
    assert out.nnz == 4 and len(weights) == 4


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
    assert i['kernel_min'] < 0.30 and i['kernel_max'] > 1.10
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert np.allclose(np.abs(i['weights']).sum(), 1.0, atol=1e-12)
    assert i['amp_pos'] == 0.5 and i['amp_neg'] == 4.0 and i['amp_tau'] == 3.0


def test_model_files_byte_identical():
    base = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/model'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (base / rel).read_bytes()
