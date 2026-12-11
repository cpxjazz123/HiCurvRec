"""Issue #1035 CANP unit test: positive bounded potentials and kernel."""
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


def test_potentials_are_positive_and_bounded():
    raw, valid, curv, scales = CAL["raw"].astype(np.float64), CAL["valid"], CAL["curvatures"], CAL["block_scales"]
    for c in (np.full(4, 0.3), np.full(4, -0.3),
              np.array([0.2, -0.5, 0.1, 0.4]), np.full(4, 1e-9)):
        score = C.curvature_score(raw, c, scales)
        p = C.potentials(c, score, valid)
        kap = C.kappa(c)
        assert np.isfinite(p).all() and np.all(p > 0)
        assert p.min() >= np.exp(-kap * C.GAMMA * C.Z) - 1e-12
        assert p.max() <= np.exp(kap * C.GAMMA * C.Z) + 1e-12
        adj = C.weighted_adjacency(W.load_graph(), p)
        assert adj.nnz and np.all(adj.data > 0)

