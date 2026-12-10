"""Issue #1035 CANP unit test: constant potentials preserve the symmetric normalisation.

The Phase 1 builders for the directed motifs compute their motif graph from a
symmetrised adjacency, so ``weighted_adjacency`` is only compared with ``A`` when
``A`` itself is symmetric; otherwise the invariant checked is that the potential
scaling does not change the *normalised* graph (which is what the SVD consumes).
"""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import canp as C  # noqa: E402
import geokernel_u1_recip as W  # noqa: E402


def test_constant_potentials_preserve_either_the_graph_or_its_normalisation():
    graph = W.load_graph().tocsr()
    ones = np.ones(graph.shape[0])
    adj = C.weighted_adjacency(graph, ones)
    if (graph - graph.T).nnz == 0:
        assert abs(adj - graph).max() <= 1e-12
    else:
        sym = ((graph + graph.T) * 0.5).tocsr()
        sym_adj = ((adj + adj.T) * 0.5).tocsr()
        assert abs(sym_adj - sym).max() <= 1e-12
