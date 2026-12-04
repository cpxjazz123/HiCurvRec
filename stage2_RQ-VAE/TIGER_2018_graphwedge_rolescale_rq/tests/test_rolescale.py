import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def test_quantiles():
    d=np.array([1.,2.,3.,4.,5.,6.,7.,8.,9.,10.]); f,c=K._sigmas(d); assert abs(f-np.quantile(d,.25))<1e-12 and abs(c-np.quantile(d,.5))<1e-12
    pf,pc=K._positive_sigmas(d); assert abs(pf-np.quantile(d,.10))<1e-12 and abs(pc-np.quantile(d,.25))<1e-12
def test_sharp_kernel():
    b=.2677458604; d=np.array([0.,1.,2.,3.,4.,5.,6.])
    sharp=K._kernel_pair(d,b,(2.5,4.5),lower_one=True); wide=K._kernel_pair(d,b,(4.5,6.5),lower_one=True)
    assert abs(sharp[0]-(1+b))<1e-12 and abs(wide[0]-(1+b))<1e-12
    mask=d>4.5; assert np.all(sharp[mask]<wide[mask])

def test_kernel_adjacency_uses_sharp_positive_bandwidth():
    from scipy.sparse import coo_matrix
    n=8; rows=[]; cols=[]
    for i in range(n):
        j=(i+1)%n; rows += [i,j]; cols += [j,i]
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()
    rng=np.random.default_rng(0); y=rng.normal(size=(n,32)); c=np.array([1.,1.,1.,1.]); st=np.ones(4); gain=.5
    default=K.kernel_adjacency(a,c,y,st,gain=gain)
    full,blocks=K._edge_distances(a,{"raw":y,"curvatures":c,"block_scales":st}); dpos=np.sqrt((blocks**2).sum(1))
    explicit=K.kernel_adjacency(a,c,y,st,gain=gain,positive_sigmas=K._positive_sigmas(dpos))
    assert (default!=explicit).nnz==0
