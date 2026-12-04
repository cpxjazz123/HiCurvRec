import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import procrustes as P
def test_orthogonality():
    rng=np.random.default_rng(0); zc=rng.normal(size=(20,32)); ze=rng.normal(size=(20,32)); v=np.ones(20,bool)
    R,aligned,err,before,after=P.procrustes_rotate(zc,ze,v)
    assert err<1e-12 and np.max(np.abs(R.T@R-np.eye(32)))<1e-12
    idx=[(0,1),(2,7),(3,19)]; d0=[np.linalg.norm(zc[i]-zc[j]) for i,j in idx]; d1=[np.linalg.norm(aligned[i]-aligned[j]) for i,j in idx]
    assert np.max(np.abs(np.array(d0)-np.array(d1)))<1e-10
def test_gates():
    lam,gr,gd=P.rank_gate(.9191702728773414,.955868638814557,.008127531813983862,.004835120197285549)
    assert abs(lam-1.0)<1e-9 and gr>0 and gd>0
    lam2,_,_=P.rank_gate(.97,.95,.01,.02); assert lam2==0.0
    lam3,_,_=P.rank_gate(.5,.6,.5,.3); assert abs(lam3-.5)<1e-12
def test_zero_fusion_is_exact():
    rng=np.random.default_rng(0); ze=rng.normal(size=(10,32)); zc=rng.normal(size=(10,32)); v=np.ones(10,bool)
    out=P.fuse_targets(ze,zc,v,0.0); assert np.max(np.abs(out-ze))==0.0
