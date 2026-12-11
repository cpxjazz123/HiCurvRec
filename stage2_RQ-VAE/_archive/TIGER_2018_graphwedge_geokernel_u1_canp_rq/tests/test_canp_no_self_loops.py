"""Issue #1035 CANP unit test: zero diagonal, exact symmetry, positive weights."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import canp as C  # noqa: E402
import geokernel_u1_wedge as W  # noqa: E402

CAL = W.load_calibration()


def _small():
    raw = CAL["raw"][:64].astype(np.float64)
    return raw, CAL["valid"][:64], CAL["curvatures"], CAL["block_scales"]


def test_weighted_adjacency_invariants():
    raw, valid, curv, scales = CAL["raw"].astype(np.float64), CAL["valid"], CAL["curvatures"], CAL["block_scales"]
    p = C.potentials(curv, C.curvature_score(raw, curv, scales), valid)
    adj = C.weighted_adjacency(W.load_graph(), p)
    assert np.all(np.asarray(adj.diagonal()) == 0.0)
    assert (adj - adj.T).nnz == 0
    assert np.all(adj.data > 0)

