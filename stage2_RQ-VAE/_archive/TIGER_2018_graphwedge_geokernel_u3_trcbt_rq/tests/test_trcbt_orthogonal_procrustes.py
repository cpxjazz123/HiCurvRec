"""Issue #1043: orthogonal-only Procrustes and raw delta stay within 0.15."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_wedge as W  # noqa: E402


def test_orthogonal_procrustes_and_raw_delta_within_trust_region():
    identity = W.load_identity()
    frozen = W.load_frozen()
    with np.load(identity["target_path"], allow_pickle=False) as data:
        coords = data["coords"]
    orth = trcbt.orthogonal_procrustes(coords, frozen["coords"], frozen["valid"])
    raw = trcbt.raw_delta(coords, frozen["coords"], frozen["valid"])
    assert orth <= 0.15 + 1e-12, orth
    assert raw <= 0.15 + 1e-12, raw
    assert abs(orth - identity["orthogonal_procrustes"]) < 1e-12
    assert abs(raw - identity["raw_delta"]) < 1e-12
    assert identity["full_procrustes"] <= 0.15 + 1e-12
