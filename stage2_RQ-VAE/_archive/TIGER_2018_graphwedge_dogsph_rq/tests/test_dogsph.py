import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def test_psi_shape():
    sig=(1.,2.,4.); d=np.array([0.,.5,1.,2.,4.,100.])
    psi=K._dog_psi_raw(d,sig)
    assert psi[0]==0.0 and psi[-1]>=0 and np.all(psi>=0)
    assert psi.max()>0 and np.argmax(psi)>0
def test_dog_kernel_bounds():
    sig=(1.,2.,4.); d=np.array([0.,.5,1.,2.,4.,100.]); b=.3
    k=K._dog_kernel(d,b,sig); assert abs(k[0]-1.0)<1e-12; assert np.all(k>=1) and np.all(k<=1+b+1e-12) and abs(k.max()-(1+b))<1e-9
def test_zero_curvature():
    from scipy.sparse import coo_matrix
    n=8; rows=[]; cols=[]
    for i in range(n): j=(i+1)%n; rows += [i,j]; cols += [j,i]
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()
    rng=np.random.default_rng(0); y=rng.normal(size=(n,32))
    assert (K.kernel_adjacency(a,np.zeros(4),y,np.ones(4),gain=0.0)!=a).nnz==0
