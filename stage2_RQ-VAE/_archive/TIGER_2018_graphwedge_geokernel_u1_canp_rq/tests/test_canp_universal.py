"""Issue #1035 CANP unit test: shared constants and no motif branch."""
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


def test_shared_constants_and_no_motif_branch():
    assert (C.C0, C.GAMMA, C.Z) == (1.0, 0.35, 2.5)
    source = (TREE / "canp.py").read_text()
    for token in ("motif", "v23", "geokernel_v", "Forman", "Ollivier", "jaccard"):
        assert token not in source.lower(), token

