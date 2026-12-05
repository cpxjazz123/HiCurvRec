import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def _edges(a):
    rows=np.repeat(np.arange(a.shape[0]), np.diff(a.indptr)); return rows, a.indices
def test_jaccard_tree_and_clique():
    # path 0-1-2: edge 0-1 has no common neighbour -> phi 0
    a=sparse.csr_matrix(([1.,1.,1.,1.],([0,1,1,2],[1,0,2,1])),shape=(3,3)); r,c=_edges(a); phi=K._jaccard_phi(a,r,c); assert np.allclose(phi,0)
    # triangle: each edge has one common neighbour among 3 -> phi=1/3
    n=3; rr=[]; cc=[]
    for i in range(n):
        for j in range(n):
            if i!=j: rr.append(i); cc.append(j)
    a=sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(n,n)); r,c=_edges(a); phi=K._jaccard_phi(a,r,c); assert np.allclose(phi,1/3)
def test_zero_curvature_identity():
    from scipy.sparse import coo_matrix
    n=8; rr=[]; cc=[]
    for i in range(n): j=(i+1)%n; rr += [i,j]; cc += [j,i]
    a=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(n,n)).tocsr(); rng=np.random.default_rng(0); y=rng.normal(size=(n,32))
    out=K.kernel_adjacency(a,np.zeros(4),y,np.ones(4),gain=0.0); assert (out!=a).nnz==0
