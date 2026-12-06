import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; ROOT=TREE.parents[1]; sys.path.insert(0,str(TREE))
import graphcoord as GC, graphm4 as GM4, zero_diag as ZD, unified_kernel as UK
import unified_template as UT

def _graph(n=32):
    rows=[]; cols=[]
    for i in range(n):
        for d in (1,3):
            j=(i+d)%n; rows.extend((i,j)); cols.extend((j,i))
    return sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))

def test_zero_curvature_end_to_end_matches_graphm4():
    g=_graph(64); ids=np.arange(64,dtype=np.int64); a=GM4.square_motif_adjacency(g)
    bd=np.random.default_rng(0).uniform(.01,2,(a.nnz,4)); sig=np.array([1.,1.1,.9,1.2])
    k=UT.kernel_adjacency(a,bd,sig,np.zeros(4),.8); assert (k!=a).nnz==0
    got,_=ZD.build_arrays(k,ids,rank=8); plain=GM4.build_arrays(g,ids,rank=8)
    for key in ('raw','coords','mu','sd','valid','item_ids'):
        assert np.array_equal(np.asarray(got[key]),np.asarray(plain[key])),key

def test_all_positive_branch_is_active_and_bounded():
    rng=np.random.default_rng(2); bd=rng.uniform(.01,3,(200,4)); sig=np.array([1.,1.1,.9,1.2]); c=np.array([.0604,.3088,.0694,.5151])
    k=UT.unified_kernel(bd,sig,c,.1164); assert np.all(k>=np.exp(-.1164)-1e-12) and np.all(k<=np.exp(.1164)+1e-12)
    near=np.array([[.2,.2,.2,.2]]); far=np.array([[3.,3.,3.,3.]])
    assert UT.unified_kernel(near,sig,c,.1164)[0]>1.0
    assert UT.unified_kernel(far,sig,c,.1164)[0]<1.0

def test_calibration_is_frozen_all_positive():
    c=UK.load_calibration(); assert np.all(c['curvatures']>0)
    assert np.allclose(c['curvatures'],[0.06044502556324005,0.3088015615940094,0.06943120062351227,0.515109658241272])
    assert abs(c['gain']-0.11637523745540235)<1e-12

def test_real_target_is_active_hash_bound():
    i=UK.load_identity(); t=GC.GraphTarget(i['target_path'])
    assert int(t.valid.sum())>0
    assert i['kernel_active'] is True and i['kernel_weight_all_one'] is False
    assert i['kernel_min']<1.0<i['kernel_max']
    assert 0.0<i['enhanced_share']<1.0 and 0.0<i['damped_share']<1.0
    assert UK._sha256(Path(i['target_path']))==i['target_sha256']

def test_model_files_byte_identical():
    base=ROOT/'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq/model'
    for rel in ('__init__.py','layers.py','model.py','utils.py'):
        assert (TREE/'model'/rel).read_bytes()==(base/rel).read_bytes()
