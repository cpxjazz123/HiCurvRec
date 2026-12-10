"""Issue #1042: the target Procrustes against Phase 1 is within the trust region."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_wedge as W  # noqa: E402


def test_procrustes_within_trust_region():
    identity = W.load_identity()
    frozen = W.load_frozen()
    with np.load(identity["target_path"], allow_pickle=False) as data:
        coords = data["coords"]
    residual = trcbt.procrustes(coords, frozen["coords"], frozen["valid"])
    assert residual <= 0.15
    assert abs(residual - identity["procrustes_vs_frozen"]) < 1e-12
