"""Issue #837: K_geo v23 on the undirected graphm3 (triangle) motif."""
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

import graphm3 as GM3  # noqa: E402
import graphcoord as GC  # noqa: E402
import curvdiff_m3 as CD  # noqa: E402
import geokernel_v23_m3 as K  # noqa: E402

M3 = np.array([0.591745913028717, 0.5432589650154114,
               0.5109094381332397, 0.3813362121582031])
WEDGE = np.array([-0.31871452927589417, 0.6222178339958191,
                  0.6609480381011963, 0.6450862288475037])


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


def _cycle(n=8):
    rows = list(range(n)) + [(i + 1) % n for i in range(n)]
    cols = [(i + 1) % n for i in range(n)] + list(range(n))
    return sparse.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, n))


def _two_triangles():
    idx = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    rows = [a for a, b in idx] + [b for a, b in idx]
    cols = [b for a, b in idx] + [a for a, b in idx]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(6, 6))


def test_zero_curvature_and_gain_are_exactly_one():
    b = np.random.default_rng(0).uniform(.01, 2, (100, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, np.zeros(4), .1164), np.ones(100))
    assert np.array_equal(K.kernel_value(b, s, M3, 0.0), np.ones(100))


def test_kernel_is_continuous_at_zero_curvature_for_both_signs():
    b = np.random.default_rng(3).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    eps = 1e-9
    for direction in (M3, -M3):
        at = K.kernel_value(b, s, direction * eps, .16092168717454267)
        zero = K.kernel_value(b, s, np.zeros(4), .16092168717454267)
        assert np.allclose(at, zero, rtol=0, atol=1e-6)


def test_kernel_is_continuous_as_gain_goes_to_zero():
    b = np.random.default_rng(4).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert np.array_equal(K.kernel_value(b, s, M3, 0.0), np.ones(50))
    assert np.allclose(K.kernel_value(b, s, M3, 1e-12), 1.0, rtol=0, atol=1e-9)


def test_m3_regime_is_the_v13_uncentred_balanced_branch():
    b = np.random.default_rng(5).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    cal = K.load_calibration()
    assert K.asymmetry(M3) == 0.0
    assert K.score_transition(M3) == 0.0
    assert K.effective_local_gate(M3) == 0.0
    k = K.kernel_value(b, s, M3, cal["gain"])
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q50 = float(np.quantile(d, .5))
    wb = M3 / np.abs(M3).sum()
    z = (2.0 * (1 - (d / (q50 + 1e-12)) ** 2) + 0.5 * (1 - r.mean(axis=1))
         + 0.2 * (wb.reshape(1, -1) * (1 - r)).sum(axis=1))
    u = z / K.robust_scale(z)  # v23 at alpha=0: no centering (v13)
    cap = K.balanced_cap(cal["gain"])
    m = cap * u / (cap + np.abs(u) + 1e-30)
    g_eff = K.curvature_gain(M3, cal["gain"])
    assert np.allclose(k, np.exp(g_eff * m), rtol=0, atol=1e-10)


def test_v23_alpha_one_regime_keeps_the_v22_centred_wedge():
    b = np.random.default_rng(6).uniform(.01, 2, (50, 4))
    s = np.array([1., 1.1, .9, 1.2])
    assert K.asymmetry(WEDGE) == 1.0
    z = K.score(b, s, WEDGE)
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d, .25))
    wb = np.abs(WEDGE) / np.abs(WEDGE).sum()
    expected = (2.0 * (1 - (d / (q25 + 1e-12)) ** 2) + 0.5 * (1 - r.mean(axis=1))
                + 0.2 * (wb.reshape(1, -1) * (1 - r)).sum(axis=1))
    assert np.allclose(z, expected, rtol=0, atol=1e-12)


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
    g = _grid(8)
    cal = K.load_calibration()
    a = GM3.triangle_adjacency(GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL)))
    _, _, blocks = K._edge_block_distances(a, cal)
    sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(4))
    out, weights = K.weighted_adjacency(a, blocks, sig, cal["curvatures"], cal["gain"])
    assert int(out.diagonal().sum()) == 0
    assert (out - out.T).nnz == 0
    assert np.isfinite(out.data).all() and np.all(out.data > 0)
    assert len(weights) == a.nnz


def test_zero_curvature_end_to_end_matches_graphm3_bitwise():
    g = sparse.csr_matrix(np.ones((8, 8)) - np.eye(8))
    ids = np.arange(g.shape[0], dtype=np.int64)
    cal = {'item_ids': ids, 'curvatures': np.zeros(4), 'gain': 0.0}
    got, ident = K.build_target(g, ids, calibration=cal, rank=4)
    plain = GM3.build_arrays(g, ids, rank=4)
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key
    assert ident['kernel_weight_all_one']


def test_same_degree_topologies_produce_different_triangle_motifs():
    c6 = _cycle(6)
    tri = _two_triangles()
    assert np.array_equal(np.asarray(c6.sum(axis=1)).ravel(),
                          np.asarray(tri.sum(axis=1)).ravel())
    a_c6 = GM3.triangle_adjacency(c6)
    a_tri = GM3.triangle_adjacency(tri)
    assert a_c6.nnz == 0
    assert a_tri.nnz > 0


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


def test_v23_target_is_bitwise_the_frozen_v13_target():
    i = K.load_identity()
    t = GC.GraphTarget(i['target_path'])
    assert int(t.valid.sum()) == int(i['valid'])
    assert K._sha256(Path(i['target_path'])) == i['target_sha256']
    assert i['asymmetry'] == 0.0
    assert i['score_transition'] == 0.0
    assert i['kernel_min'] < 1.0 < i['kernel_max']
    assert i['target_sha256'] == 'd9ae32121a5c3a216bda28270c1bbbc49ea0c654538dfc9850db1929f480b861'
    got = np.load(i['target_path'])
    ref = np.load(ROOT / "results/research/issue796/graphm3_geokernel_v13_coords.npz")
    for key in ('raw', 'coords', 'mu', 'sd', 'valid', 'item_ids'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(ref[key])), key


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


def test_no_motif_branch_and_no_lookup():
    source = Path(K.__file__).read_text()
    for token in ("amplitude_map.npz", "np.interp", "spline", "UnivariateSpline", "motif =="):
        assert token not in source, token
    assert not hasattr(K, "AMPLITUDE_MAP_REL")


def test_diagnosis_and_migration_match():
    diag = json.loads((ROOT / 'results/research/issue839/DIAGNOSIS.json').read_text())
    assert diag['schema'] == 'genrec.issue839.diagnosis/1'
    assert diag['choice'] == 'V23_M3_ALPHA_GATED_CENTERING'
    m = diag['m3']
    assert m['asymmetry'] == 0.0
    assert m['score_transition'] == 0.0
    assert m['anisotropy'] == pytest.approx(0.15379900578708344, abs=1e-12)
    assert m['kernel_v23']['min'] < 1.0 < m['kernel_v23']['max']
    assert m['target']['sha256'] == K.load_identity()['target_sha256']
    assert diag['comparison']['procrustes_v23_vs_v13'] < 0.05
    assert diag['comparison']['procrustes_v23_vs_579'] > 0.3
    assert diag['comparison']['procrustes_v23_vs_v7'] < 0.3


def test_model_files_byte_identical_to_copy_source():
    source = ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq'
    for rel in ('__init__.py', 'layers.py', 'model.py', 'utils.py'):
        assert (TREE / 'model' / rel).read_bytes() == (source / 'model' / rel).read_bytes(), rel
