import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; ROOT=TREE.parents[1]; sys.path.insert(0,str(TREE))
import graphcoord as GC, graphm3 as GM3, geokernel_v6_m3 as K

def _graph(n=64):
    rows=[]; cols=[]
    for i in range(n):
        for d in (1,2):
            j=(i+d)%n; rows.extend((i,j)); cols.extend((j,i))
    return sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))

def test_zero_curvature_and_gain_are_one():
    b=np.random.default_rng(0).uniform(.01,2,(100,4)); s=np.array([1.,1.1,.9,1.2])
    assert np.array_equal(K.kernel_value(b,s,np.zeros(4),.5),np.ones(100))
    assert np.array_equal(K.kernel_value(b,s,np.array([.06,.3,.07,.5]),0.0),np.ones(100))

def test_all_positive_curvature_has_both_branches():
    b=np.random.default_rng(1).uniform(.01,2,(100,4)); s=np.array([1.,1.1,.9,1.2]); c=np.array([.06,.3,.07,.5])
    k=K.kernel_value(b,s,c,.12); assert np.all(np.isfinite(k)) and np.all(k>0) and np.any(k>1) and np.any(k<1)

def test_kernel_is_continuous_across_zero_curvature():
    b=np.random.default_rng(4).uniform(.01,2,(100,4)); s=np.array([1.,1.1,.9,1.2])
    plus=K.kernel_value(b,s,np.array([1e-6,.3,.07,.5]),.12); minus=K.kernel_value(b,s,np.array([-1e-6,.3,.07,.5]),.12)
    assert np.max(np.abs(plus-minus))<1e-5

def test_mixed_curvature_is_positive_and_finite():
    b=np.random.default_rng(2).uniform(.01,2,(100,4)); s=np.array([1.,1.1,.9,1.2]); c=np.array([-.2,.3,.07,.5])
    k=K.kernel_value(b,s,c,.12); assert np.all(np.isfinite(k)) and np.all(k>0)

def test_zero_curvature_end_to_end_matches_graphm3():
    g=_graph(64); ids=np.arange(64,dtype=np.int64); cal={'item_ids':ids,'curvatures':np.zeros(4),'gain':0.0}
    got,_=K.build_target(g,ids,calibration=cal,rank=8); plain=GM3.build_arrays(g,ids,rank=8)
    for key in ('raw','coords','mu','sd','valid','item_ids'):
        assert np.array_equal(np.asarray(got[key]),np.asarray(plain[key])),key

def test_real_target_active_hash_bound():
    i=K.load_identity(); t=GC.GraphTarget(i['target_path']); assert int(t.valid.sum())>0
    assert i['kernel_min']<1.0<i['kernel_max'] and i['enhanced_share']>0.4 and i['damped_share']>0.4
    assert K._sha256(Path(i['target_path']))==i['target_sha256']

def test_model_byte_identical():
    base=ROOT/'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq/model'
    for rel in ('__init__.py','layers.py','model.py','utils.py'):
        assert (TREE/'model'/rel).read_bytes()==(base/rel).read_bytes()
