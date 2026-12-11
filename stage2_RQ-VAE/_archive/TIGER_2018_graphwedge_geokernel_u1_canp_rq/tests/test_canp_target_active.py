"""Issue #1036 U1b test: the target is active for a non-zero calibration."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import geokernel_u1_wedge as W  # noqa: E402


def _procrustes(a, b, valid):
    u, _, vt = np.linalg.svd(a[valid].T @ b[valid])
    r = a[valid] @ u @ vt - b[valid]
    return float(np.linalg.norm(r) / max(np.linalg.norm(b[valid]), 1e-30))


def test_target_is_active_and_differs_from_phase1():
    arrays, identity = W.build_target()
    base = W.M.build_arrays(W.load_graph(), W.load_calibration()["item_ids"])
    assert identity["kernel_active"] and not identity["degenerate"]
    assert identity["potential_stage"] == "normalized_operator"
    assert identity["operator_delta_nnz"] > 0
    assert str(arrays["content_digest"]) != str(base["content_digest"])
    x = np.asarray(arrays["coords"], dtype=np.float64)
    b = np.asarray(base["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool)
    assert np.isfinite(x[valid]).all()
    assert _procrustes(x, b, valid) > 1e-3
