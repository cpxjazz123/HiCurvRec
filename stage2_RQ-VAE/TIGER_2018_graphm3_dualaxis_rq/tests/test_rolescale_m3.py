import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel_m3 as K
def test_positive_quantiles():
    d=np.array([1.,2.,3.,4.,5.,6.,7.,8.,9.,10.]); f,c=K._positive_sigmas(d)
    assert abs(f-np.quantile(d,.10))<1e-12 and abs(c-np.quantile(d,.25))<1e-12 and 0<f<=c
def test_zero_curvature():
    from scipy.sparse import coo_matrix
    n=8; rows=[]; cols=[]
    for i in range(n): j=(i+1)%n; rows += [i,j]; cols += [j,i]
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()
    rng=np.random.default_rng(0); y=rng.normal(size=(n,32))
    out=K.kernel_adjacency(a,np.zeros(4),y,np.ones(4),gain=0.0)
    assert (out!=a).nnz==0
def test_real_m3_sigmas():
    import json
    ident=json.loads(Path('results/research/issue631/m3_rolescale_coords.npz.identity.json').read_text()) if Path('results/research/issue631/m3_rolescale_coords.npz.identity.json').exists() else None
    if ident: assert abs(ident['positive_sigma_coarse']-.658132313432)<1e-9 and ident['positive_sigma_fine']<ident['positive_sigma_coarse']
