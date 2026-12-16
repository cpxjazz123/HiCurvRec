"""Issue #1060: v25 L1-preserving two-scale edge-weight invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import v25_edgeweight as EW  # noqa: E402


def _stub_graph():
    rows = np.array([0, 1, 0, 2, 1, 2, 2, 3])
    cols = np.array([1, 0, 2, 0, 2, 1, 3, 2])
    data = np.array([5.0, 5.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    return sparse.csr_matrix((data, (rows, cols)), shape=(4, 4))


def test_zero_curvature_is_bitwise_identity():
    a = _stub_graph()
    out, weights, local, fingerprint = EW.weighted_adjacency(
        a, np.zeros(a.shape[0]), 1.0, k=1)
    assert np.array_equal(out.indptr, a.indptr)
    assert np.array_equal(out.indices, a.indices)
    assert np.array_equal(out.data, a.data)
    assert np.all(weights == 1.0)
    assert local.dtype == bool
    assert len(fingerprint) == 24


def test_mutual_top_k_local_edges_are_untouched():
    a = _stub_graph()
    out, weights, local, _ = EW.weighted_adjacency(
        a, np.array([0.5, -0.5, 1.0, -1.0]), 0.75, k=1)
    # mutual top-1: 0-1 (w5) and 2-3 (w3); 0-2 and 1-2 are long-range.
    expected_local = np.zeros(a.nnz, dtype=bool)
    for idx, (i, j) in enumerate(zip(
            np.repeat(np.arange(a.shape[0]), np.diff(a.indptr)), a.indices)):
        expected_local[idx] = (int(i), int(j)) in {(0, 1), (1, 0), (2, 3), (3, 2)}
    assert np.array_equal(local, expected_local)
    assert np.all(weights[local] == 1.0)
    assert np.allclose(out.data[local], a.data[local])
    assert np.any(weights[~local] != 1.0)


def test_long_range_weights_are_positive_bounded_symmetric_zero_diagonal():
    a = _stub_graph()
    curvature = np.array([-2.0, -1.0, 0.5, 2.0])
    gain = 0.75
    out, weights, local, fingerprint = EW.weighted_adjacency(a, curvature, gain, k=1)
    assert (out - out.T).nnz == 0
    assert np.all(np.asarray(out.diagonal()) == 0.0)
    assert np.all(out.data > 0.0)
    assert np.all(weights >= np.exp(-gain)) and np.all(weights <= np.exp(gain))
    assert np.all(weights[local] == 1.0)
    assert np.any(weights[~local] != 1.0)
    assert len(fingerprint) == 24


def test_partition_and_fingerprint_are_deterministic():
    a = _stub_graph()
    c = np.array([-2.0, -1.0, 0.5, 2.0])
    first = EW.weighted_adjacency(a, c, 0.75, k=1)
    second = EW.weighted_adjacency(a, c, 0.75, k=1)
    assert np.array_equal(first[1], second[1])
    assert np.array_equal(first[2], second[2])
    assert first[3] == second[3]
    assert np.array_equal(first[0].indptr, second[0].indptr)
    assert np.array_equal(first[0].indices, second[0].indices)
    assert np.array_equal(first[0].data, second[0].data)


def test_kernel_gradient_is_nonzero():
    torch = pytest.importorskip("torch")
    ci = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    cj = torch.tensor([0.25, -0.75, 1.5], dtype=torch.float64, requires_grad=True)
    gain = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(EW.kernel_torch, (ci, cj, gain), eps=1e-6, atol=1e-5)
    loss = EW.kernel_torch(ci, cj, gain).sum()
    loss.backward()
    assert torch.isfinite(ci.grad).all() and float(ci.grad.abs().sum()) > 0.0


def test_zero_curvature_target_returns_frozen_reference(tmp_path):
    n = 5
    frozen_path = tmp_path / "frozen.npz"
    np.savez(frozen_path, coords=np.zeros((n, 32)), valid=np.ones(n, dtype=np.uint8),
             item_ids=np.arange(n, dtype=np.int64),
             content_digest=np.array("frozen-digest"))

    class Ref:
        def __init__(self, path):
            self.path = Path(path)

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("zero-curvature branch ran the edge builder")

    target, identity = EW.build_v25_target(
        frozen_path=frozen_path, graph=None, base_build=should_not_run,
        target_cls=Ref, on_target_path=tmp_path / "unused.npz", seed=42, rank=32,
        curvatures=np.zeros(n), gain=1.0)
    assert identity["branch"] == "OFF"
    assert identity["kernel_local_all_one"] is True
    assert identity["target_digest"] == identity["frozen_digest"]
    assert target.path == frozen_path


def test_no_motif_name_branching_in_the_edge_builder():
    source = (TREE / "v25_edgeweight.py").read_text().lower()
    for motif in ("graphwedge", "graphffl", "graphm3", "graphm4", "graphm3_", "graphm4_"):
        assert motif not in source
