import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; ROOT=TREE.parents[1]; sys.path.insert(0,str(TREE))
import graphcoord as GC, graphm3 as GM3, zero_diag as ZD, geokernel_v5_m3 as K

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

def test_sign_inversion_identical():
    b=np.random.default_rng(1).uniform(.01,2,(100,4)); s=np.array([1.,1.1,.9,1.2]); c=np.array([.06,.3,.07,.5])
    assert np.allclose(K.kernel_value(b,s,c,.12),K.kernel_value(b,s,-c,.12),atol=1e-15)

def test_zero_curvature_end_to_end_matches_graphm3():
    g=_graph(64); ids=np.arange(64,dtype=np.int64)
    cal={'item_ids':ids,'curvatures':np.zeros(4),'gain':0.0}
    got,_=K.build_target(g,ids,calibration=cal,rank=8); plain=GM3.build_arrays(g,ids,rank=8)
    for key in ('raw','coords','mu','sd','valid','item_ids'):
        assert np.array_equal(np.asarray(got[key]),np.asarray(plain[key])),key

def test_bounds():
    b=np.random.default_rng(3).uniform(.01,3,(100,4)); s=np.array([1.,1.1,.9,1.2]); c=np.array([.06,.31,.07,.52])
    k=K.kernel_value(b,s,c,.1164)
    assert np.all(np.isfinite(k)) and np.all(k>0)

def test_real_target_active_hash_bound():
    i=K.load_identity(); t=GC.GraphTarget(i['target_path']); assert int(t.valid.sum())>0
    assert i['kernel_active'] and not i['kernel_weight_all_one']
    assert i['kernel_min']<1.0<i['kernel_max']
    assert K._sha256(Path(i['target_path']))==i['target_sha256']

def test_model_byte_identical():
    base=ROOT/'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq/model'
    for rel in ('__init__.py','layers.py','model.py','utils.py'):
        assert (TREE/'model'/rel).read_bytes()==(base/rel).read_bytes()
