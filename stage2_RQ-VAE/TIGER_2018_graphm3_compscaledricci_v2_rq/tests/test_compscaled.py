from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import compscaled as CS, graphcoord as GC, zero_diag as ZD


def _graph():
    a=sparse.csr_matrix((np.ones(12*11),([i for i in range(12) for j in range(12) if i!=j],[j for i in range(12) for j in range(12) if i!=j])),shape=(12,12))
    k3=sparse.csr_matrix((np.ones(6),([0,1,1,2,2,0],[1,0,2,1,0,2])),shape=(3,3))
    return sparse.block_diag([a,k3],format='csr')


def test_component_scale_and_k3_singular_value():
    a=_graph(); lam,labels,sizes,mmax=CS.component_scale(a)
    assert sizes.max()==12 and sizes.min()==3
    gs,degree,lam,labels,sizes,mmax=CS.scaled_diffusion(a)
    assert np.max(np.abs(gs.diagonal()))==0.0
    sub=gs[12:15,12:15].toarray()
    singular=np.sort(svds(sparse.csr_matrix(sub),k=2,which='LM',v0=np.ones(3),tol=1e-12,maxiter=10000)[1])[::-1]
    assert abs(float(singular.max())-0.625)<1e-10


def test_scaling_after_diffusion_is_symmetric_and_giant_block_preserved():
    a=_graph(); gs,degree,lam,labels,sizes,mmax=CS.scaled_diffusion(a)
    assert (gs-gs.T).nnz==0
    giant=gs[:12,:12]
    _,g0,_=GC.diffusion_matrix(a[:12,:12])
    assert np.allclose(giant.toarray(),g0.toarray(),atol=1e-12)


def test_valid_component_count_excludes_isolated_nodes_and_unscaled_diagnostics():
    rows, cols = [], []
    for i in range(12):
        for j in range(12):
            if i != j:
                rows.append(i); cols.append(j)
    for i, j in ((12, 13), (13, 12), (13, 14), (14, 13), (12, 14), (14, 12)):
        rows.append(i); cols.append(j)
    g = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(16, 16))
    _, diag = CS.build_arrays(g, np.arange(16, dtype=np.int64), rank=8)
    assert diag["num_components_valid"] == 2
    assert len(diag["unscaled_top10"]) == 8
    assert "unscaled_top32_small_comp_dims" in diag
    assert diag["diagonal_max_abs"] == 0.0
