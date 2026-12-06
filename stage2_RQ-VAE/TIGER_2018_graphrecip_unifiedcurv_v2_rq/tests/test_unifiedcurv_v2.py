"""Issue #730: unified v2 radial-envelope kernel tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphrecip as GREC  # noqa: E402
import unifiedkernel_v2 as K  # noqa: E402
import unified_zero_diag as UZD  # noqa: E402


def _recip_graph(n=32):
    rows, cols = [], []
    for i in range(n):
        j = (i + 1) % n
        rows.extend((i, j)); cols.extend((j, i))
    for i in range(0, n, 4):
        j = (i + 2) % n
        rows.extend((i, j)); cols.extend((j, i))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _zero_calibration(n=32):
    return {"raw": np.zeros((n, 32), dtype=np.float64),
            "curvatures": np.zeros(4, dtype=np.float64),
            "block_scales": np.ones(4, dtype=np.float64), "item_ids": np.arange(n)}


def test_zero_curvature_is_bitwise_weight_one():
    a = GREC.motif_matrix(_recip_graph())[0].copy()
    restored = K.kernel_adjacency(a, _zero_calibration(), gain=0.7)
    assert (restored != a).nnz == 0


def test_zero_gain_is_bitwise_weight_one_with_nonzero_curvature():
    a = GREC.motif_matrix(_recip_graph())[0].copy()
    cal = {"raw": np.random.default_rng(0).normal(size=(a.shape[0], 32)),
           "curvatures": np.asarray([-0.7, -0.6, 0.5, 0.4]),
           "block_scales": np.ones(4), "item_ids": np.arange(a.shape[0])}
    restored = K.kernel_adjacency(a, cal, gain=0.0)
    assert (restored != a).nnz == 0


def test_kernel_sign_and_identity():
    dn = np.asarray([0.4, 2.0, 1.0])
    dp = np.asarray([1.0, 1.0, 1.0])
    got = K.kernel_value(dn, dp, 1.0, 1.0, 0.5, 0.5)
    assert got[0] < 1.0
    assert got[1] > 1.0
    assert abs(got[2] - 1.0) < 1e-15


def test_radial_envelope_breaks_diagonal_blind_spot():
    assert abs(float(K.kernel_value(np.array([1.0]), np.array([1.0]), 1.0, 1.0, 0.9)[0]) - 1.0) < 1e-15
    near = float(K.kernel_value(np.array([0.2]), np.array([0.2]), 1.0, 1.0, 0.9)[0])
    far = float(K.kernel_value(np.array([3.0]), np.array([3.0]), 1.0, 1.0, 0.9)[0])
    assert near > 1.0
    assert far < 1.0
    assert abs(float(K.kernel_value(np.array([0.2]), np.array([0.2]), 1.0, 1.0, 0.0)[0]) - 1.0) < 1e-15


def test_kernel_is_bounded_and_symmetric():
    rng = np.random.default_rng(7)
    dn = rng.uniform(0.01, 4.0, 500)
    dp = rng.uniform(0.01, 4.0, 500)
    g, alpha = 0.9, 0.5
    got = K.kernel_value(dn, dp, 1.3, 0.8, g, alpha)
    assert np.isfinite(got).all()
    assert np.all(got >= np.exp(-g * alpha) - 1e-12)
    assert np.all(got <= np.exp(g * alpha) + 1e-12)
    swapped = K.kernel_value(dp, dn, 0.8, 1.3, g, alpha)
    assert np.isfinite(swapped).all()
    # The kernel is edge-symmetric (u<->v), not subspace-swap-inverse: the
    # radial envelope is even in the total scale.
    ring = _recip_graph(32)
    cal = K.load_calibration()
    adj = K.kernel_adjacency(ring, cal)
    assert (adj - adj.T).nnz == 0


def test_zero_curvature_end_to_end_matches_graphrecip():
    graph = _recip_graph(64)
    ids = np.arange(64, dtype=np.int64)
    a = GREC.motif_matrix(graph)[0]
    cal = _zero_calibration(64)
    kernel = K.kernel_adjacency(a, cal, gain=0.7)
    got, diag = UZD.build_arrays(kernel, ids, rank=8)
    plain = GREC.build_arrays(graph, ids, rank=8)
    assert diag["diagonal_max_abs"] == 0.0
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key


def test_self_loop_is_removed_by_the_kernel():
    a = _recip_graph(32).tolil()
    a.setdiag(1.0)
    a = a.tocsr()
    cal = K.load_calibration()
    out = K.kernel_adjacency(a, cal)
    assert np.all(out.diagonal() == 0.0)
    clean = K.kernel_adjacency(_recip_graph(32), cal)
    assert np.allclose(out.toarray(), clean.toarray())


def test_same_degree_topology_changes_the_kernel():
    rows, cols = [], []
    for i in range(16):
        u, v = i, (i + 1) % 16
        rows.extend((u, v)); cols.extend((v, u))
    ring = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(16, 16))
    # Same node degrees, different edge placement (two disjoint reciprocal 8-cycles).
    rows, cols = [], []
    for block in (0, 8):
        for i in range(8):
            u, v = block + i, block + (i + 1) % 8
            rows.extend((u, v)); cols.extend((v, u))
    disjoint = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(16, 16))
    assert np.array_equal(np.asarray(ring.sum(axis=1)).ravel(), np.asarray(disjoint.sum(axis=1)).ravel())
    cal = K.load_calibration()
    cal = {"raw": cal["raw"][:16], "curvatures": cal["curvatures"],
           "block_scales": cal["block_scales"], "item_ids": np.arange(16)}
    a = K.kernel_adjacency(ring, cal)
    b = K.kernel_adjacency(disjoint, cal)
    assert a.nnz == b.nnz
    assert not np.allclose(a.toarray(), b.toarray())


def test_curvdiff_mixed_gradient_is_nonzero():
    import curvdiff_mixed as CD
    alpha = torch.tensor([0.3, -0.4, 0.7, -0.2], dtype=torch.float64, requires_grad=True)
    u = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    v = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    scales = torch.tensor([0.84, 0.69, 0.99, 0.99], dtype=torch.float64)
    def scalar(a):
        return CD.manifold_distance(u, v, CD.curvature(a), scales).sum()
    assert torch.autograd.gradcheck(scalar, (alpha,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_real_target_activation_and_identity():
    identity = K.load_identity()
    target = GREC.RecipTarget(identity["target_path"])
    assert int(target.valid.sum()) == 2052
    c = np.asarray(identity["curvatures"])
    assert np.all(c[:2] < 0.0) and np.all(c[2:] > 0.0)
    assert identity["kernel_active"] is True
    assert identity["gain"] > 0.9
    assert identity["sigma_negative"] > 0 and identity["sigma_positive"] > 0
    assert 0.4 < identity["enhanced_share"] < 0.6
    assert 0.4 < identity["damped_share"] < 0.6
    assert identity["kernel_min"] < 1.0 < identity["kernel_max"]
    assert K._sha256(Path(identity["target_path"])) == identity["target_sha256"]


def test_calibration_sign_contract():
    cal = K.load_calibration()
    assert np.all(cal["curvatures"][:2] < 0.0)
    assert np.all(cal["curvatures"][2:] > 0.0)
    assert np.all(cal["block_scales"] > 0.0)
    assert 0.9 < cal["gain"] < 1.0
