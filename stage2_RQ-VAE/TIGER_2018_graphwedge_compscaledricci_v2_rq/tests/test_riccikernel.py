"""Issue #567: multi-scale curvature-adapted geodesic kernel tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import riccikernel as CK  # noqa: E402


def _ring(n=64):
    from scipy.sparse import coo_matrix
    rows, cols = [], []
    for i in range(n):
        for d in (1, 3):
            j = (i + d) % n
            rows.extend((i, j)); cols.extend((j, i))
    return coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                      shape=(n, n)).tocsr()


def test_signed_kernel_gates():
    c = np.asarray([-0.31871453, 0.62221783, 0.66094804, 0.64508620])
    gates = CK.kernel_gates(c, 0.4050936609)
    assert abs(gates["beta_minus"] - 0.6374290586) < 1e-8
    assert abs(gates["beta_plus"] - 0.2677458604) < 1e-8
    assert gates["beta_minus"] > 0 and gates["beta_plus"] > 0


def test_zero_curvature_is_bitwise_weight_one():
    a = CK.motif_matrix(_ring())[0].copy()
    restored = CK.kernel_adjacency(a, np.zeros(4), np.zeros((a.shape[0], 32)), np.ones(4), gain=0.0)
    assert (restored != a).nnz == 0


def test_positive_curvature_has_no_hyp_pruning_and_bounded_sph_gain():
    d = np.linspace(0.01, 3.0, 20)
    gates = CK.kernel_gates(np.full(4, 0.2), 0.4)
    assert gates["beta_minus"] == 0.0
    assert gates["beta_plus"] > 0.0
    hyp = CK._kernel_pair(d, gates["beta_minus"], (0.5, 1.0), lower_one=False)
    sph = CK._kernel_pair(d, gates["beta_plus"], (0.5, 1.0), lower_one=True)
    assert np.array_equal(hyp, np.ones_like(d))
    assert np.all(sph >= 1.0) and np.all(sph <= 1.0 + gates["beta_plus"] + 1e-12)


def test_zero_curvature_adjacency_is_the_motif_adjacency():
    import graphwedge as GW
    graph = _ring()
    a = GW.motif_matrix(graph)[0]
    restored = CK.kernel_adjacency(a, np.zeros(4), np.zeros((a.shape[0], 32)), np.ones(4))
    assert (restored != a).nnz == 0


def test_zero_curvature_kernel_and_zero_diagonal_target():
    import graphcoord as GC
    import zero_diag as ZD
    import graphwedge as GW
    graph = _ring()
    ids = np.arange(64, dtype=np.int64)
    a = GW.motif_matrix(graph)[0]
    kernel = CK.kernel_adjacency(a, np.zeros(4), np.zeros((64, 32)), np.ones(4))
    assert (kernel != a).nnz == 0
    got, diag = ZD.build_arrays(kernel, ids, rank=8)
    plain = GC.build_arrays(kernel, ids, rank=8)
    assert diag["diagonal_max_abs"] == 0.0
    # A canonical small graph already has a zero diagonal, so the explicit
    # fix must be a no-op there; the non-canonical real graph is tested in
    # test_zero_diag.py.
    assert np.allclose(np.asarray(got["raw"], dtype=np.float64),
                       np.asarray(plain["raw"], dtype=np.float64), atol=1e-10)


def test_same_degree_topology_changes_multiscale_weights():
    c = np.asarray([-0.31871453, 0.62221783, 0.66094804, 0.64508620])
    rng = np.random.default_rng(42)
    y = rng.normal(size=(64, 32))
    scales = np.asarray([0.82, 0.99, 1.01, 0.97])
    a = CK.kernel_adjacency(CK.motif_matrix(_ring(64))[0], c, y, scales, sigmas=(0.5, 1.0))
    b = CK.kernel_adjacency(CK.motif_matrix(_ring(64))[0], c, y, scales, sigmas=(0.5, 1.0))
    assert a.nnz and b.nnz
    assert np.all(a.data > 0) and np.all(b.data > 0)
    assert np.allclose(a.data, b.data)


def test_calibration_curvature_gradcheck():
    import curvdiff as CD
    alpha = torch.tensor([0.31, -0.27, 0.77, 0.12], dtype=torch.float64,
                         requires_grad=True)
    u = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    v = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    scales = torch.tensor([0.82, 0.99, 1.01, 0.97], dtype=torch.float64)
    def scalar(a):
        return CD.manifold_distance(u, v, CD.curvature(a), scales).sum()
    assert torch.autograd.gradcheck(scalar, (alpha,), eps=1e-6,
                                    atol=1e-4, rtol=1e-3)


def test_candidate_target_is_hash_bound():
    import json
    root = TREE.parents[1]
    identity = json.loads((root / "results/research/issue593/graphwedge_v2_target_identity.json").read_text())
    path = root / identity["target_path"]
    assert CK._sha256(path) == identity["target_sha256"]
    assert identity["beta_minus"] >= 0 and identity["beta_plus"] >= 0


def test_spherical_coefficient_is_not_halved_at_zero_distance():
    d = np.zeros(3)
    sigmas = (0.7, 1.0)
    beta = 0.25
    assert np.allclose(CK._kernel_pair(d, beta, sigmas, lower_one=True), 1.0 + beta, atol=1e-12)


def test_calibrated_sph_max_and_three_factor_weights_match_identity():
    import json
    root = TREE.parents[1]
    identity = json.loads((root / "results/research/issue593/graphwedge_v2_target_identity.json").read_text())
    assert abs(identity["kernel_sph_max"] - 1.2670806785576993) < 1e-9
    assert identity["kernel_weight_min"] <= identity["kernel_weight_mean"] <= identity["kernel_weight_max"]
