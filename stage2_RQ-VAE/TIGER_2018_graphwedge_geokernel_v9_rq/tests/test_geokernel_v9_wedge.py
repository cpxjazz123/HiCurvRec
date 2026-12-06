"""Issue #777: K_geo v9 analytic kernel on the graphwedge motif."""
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
import geokernel_v9_wedge as K  # noqa: E402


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
    b = np.random.default_rng(2).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    c = np.array([-.2, .3, .07, .5])
    k = K.kernel_value(b, s, c, .12)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.any(k > 1) and np.any(k < 1)
    assert np.all(k <= np.exp(.12))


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
    sigmas = np.ones(4)
    out, weights = K.weighted_adjacency(a, blocks, sigmas, np.array([.1, .2, .3, .4]), .2)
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
    a_cycle = GW.wedge_adjacency(cycle)
    blocks = np.full((a_cycle.nnz, 4), .5)
    out, _ = K.weighted_adjacency(a_cycle, blocks, np.ones(4),
                                  np.array([.1, .2, .3, .4]), .2)
    assert out.nnz == 12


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
    assert i['kernel_min'] < 1.0 < i['kernel_max']
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert np.allclose(np.abs(i['weights']).sum(), 1.0, atol=1e-12)


def test_model_files_byte_identical():
    base = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/model'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (base / rel).read_bytes()
