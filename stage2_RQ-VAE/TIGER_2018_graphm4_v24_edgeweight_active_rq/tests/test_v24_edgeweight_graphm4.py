"""Issue #1058: v24 edge-weight invariants and zero-curvature degeneration."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import v24_edgeweight as EW  # noqa: E402


def _cycle():
    n = 6
    rows = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0])
    cols = np.array([1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5])
    data = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0])
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def test_zero_curvature_is_bitwise_identity():
    a = _cycle()
    out, weights, _ = EW.weighted_adjacency(a, np.zeros(a.shape[0]), 1.0)
    assert np.array_equal(out.indptr, a.indptr)
    assert np.array_equal(out.indices, a.indices)
    assert np.array_equal(out.data, a.data)
    assert np.all(weights == 1.0)


def test_edge_weights_are_positive_bounded_symmetric_and_zero_diagonal():
    a = _cycle()
    curvature = np.array([-2.0, -1.0, 0.5, 1.0, 2.0, 0.0])
    gain = 0.75
    out, weights, fingerprint = EW.weighted_adjacency(a, curvature, gain)
    assert (out - out.T).nnz == 0
    assert np.all(np.asarray(out.diagonal()) == 0.0)
    assert np.all(out.data > 0.0)
    assert np.all(weights >= np.exp(-gain)) and np.all(weights <= np.exp(gain))
    assert not np.all(weights == 1.0)
    assert len(fingerprint) == 24


def test_kernel_gradient_is_nonzero():
    torch = pytest.importorskip("torch")
    ci = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    cj = torch.tensor([0.25, -0.75, 1.5], dtype=torch.float64, requires_grad=True)
    gain = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(EW.kernel_torch, (ci, cj, gain), eps=1e-6, atol=1e-5)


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

    target, identity = EW.build_v24_target(
        frozen_path=frozen_path, graph=None, base_build=should_not_run,
        target_cls=Ref, on_target_path=tmp_path / "unused.npz", seed=42, rank=32,
        curvatures=np.zeros(n), gain=1.0)
    assert identity["branch"] == "OFF"
    assert identity["target_digest"] == identity["frozen_digest"]
    assert target.path == frozen_path
