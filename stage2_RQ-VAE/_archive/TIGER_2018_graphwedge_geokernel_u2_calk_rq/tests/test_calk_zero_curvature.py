"""Issue #1039: zero curvature makes CALK bitwise equal to the frozen loss."""
import sys
from pathlib import Path
import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import calk  # noqa: E402
import graphcoord as GC  # noqa: E402

rng = np.random.default_rng(11)
raw = rng.standard_normal((64, 32))
scales = np.array([1.0, 2.0, 0.5, 3.0])
valid = np.ones(64, dtype=bool)
valid[:4] = False
curv = np.zeros(4)


def _losses(weights):
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 4).double()
    quant = torch.randn(64, 8, dtype=torch.float64, requires_grad=True)
    target = torch.randn(64, 4, dtype=torch.float64)
    mask = torch.from_numpy(valid)
    got = calk.weighted_graph_coordinate_loss(head, quant, target, mask, weights,
                                              weight=0.7, delta=1.1)
    ref = GC.graph_coordinate_loss(head, quant, target, mask, weight=0.7, delta=1.1)
    return got, ref


def test_zero_curvature_is_degenerate_and_all_ones():
    w, degenerate = calk.weights_from_arrays(raw, curv, scales, valid)
    assert degenerate
    assert np.array_equal(w, np.ones(64))


def test_zero_curvature_delegates_bitwise():
    got, ref = _losses(None)
    assert torch.equal(got, ref)
