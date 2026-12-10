"""Issue #1036 U1b test: S' = D_p S D_p is symmetric, finite and non-trivial."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import canp as C  # noqa: E402
import geokernel_u1_recip as W  # noqa: E402


def test_normalized_operator_scaling_is_symmetric_and_active():
    cal = W.load_calibration()
    graph = W.load_graph()
    s = W.M.motif_matrix(graph)[2]
    s = ((s + s.T) * 0.5).tocsr()
    p = C.potentials(cal["curvatures"],
                     C.curvature_score(cal["raw"], cal["curvatures"], cal["block_scales"]),
                     cal["valid"])
    sp = C.weighted_adjacency(s, p)
    assert (sp - sp.T).nnz == 0
    assert np.isfinite(sp.data).all()
    assert np.all(sp.data > 0)
    assert (sp - s).nnz > 0
