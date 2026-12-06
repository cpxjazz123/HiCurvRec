import sys
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; ROOT=TREE.parents[1]; sys.path.insert(0,str(TREE))
import graphwedge as GW, graphcoord as GC, zero_diag as ZD, unified_kernel as UK
import unified_template as UT


def _graph(n=32):
    rows=[]; cols=[]
    for i in range(n):
        for d in (1,3):
            j=(i+d)%n; rows.extend((i,j)); cols.extend((j,i))
    return sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))


def test_zero_curvature_end_to_end_matches_wedge_baseline():
    g=_graph(64); ids=np.arange(64,dtype=np.int64); a=GW.motif_matrix(g)[0]
    bd=np.random.default_rng(0).uniform(.01,2,(a.nnz,4)); sig=np.array([1.,1.1,.9,1.2])
    k=UT.kernel_adjacency(a,bd,sig,np.zeros(4),.8)
    assert (k!=a).nnz==0
    got,_=ZD.build_arrays(k,ids,rank=8); plain=GW.build_arrays(g,ids,rank=8)
    for key in ('raw','coords','mu','sd','valid','item_ids'):
        assert np.array_equal(np.asarray(got[key]),np.asarray(plain[key])),key


def test_template_bounds_and_diag_zero():
    rng=np.random.default_rng(2); bd=rng.uniform(.01,3,(100,4)); sig=np.array([1.,1.1,.9,1.2]); c=np.array([-.3,.6,.2,.5])
    k=UT.unified_kernel(bd,sig,c,.7)
    assert np.all(k>=np.exp(-.7)-1e-12) and np.all(k<=np.exp(.7)+1e-12)
    a=_graph(20); bd=np.random.default_rng(3).uniform(.01,3,(a.nnz,4))
    out=UT.kernel_adjacency(a,bd,sig,c,.7)
    assert (out-out.T).nnz==0 and np.all(out.diagonal()==0)


def test_calibration_is_the_frozen_wedge_free_sign_fit():
    c=UK.load_calibration()
    assert np.allclose(c['curvatures'],[-0.31871452927589417,0.6222178339958191,0.6609480381011963,0.6450862288475037])
    assert c['curvatures'][0] < 0 and np.all(c['curvatures'][1:] > 0)
    assert abs(c['gain']-0.40509366091111926) < 1e-12


def test_real_target_is_active_and_hash_bound():
    i=UK.load_identity(); t=GW.WedgeTarget(i['target_path'])
    assert int(t.valid.sum())==9913
    assert i['kernel_active'] is True and i['kernel_weight_all_one'] is False
    assert i['kernel_min'] < 1.0 < i['kernel_max']
    assert 0.0 < i['enhanced_share'] < 1.0 and 0.0 < i['damped_share'] < 1.0
    assert UK._sha256(Path(i['target_path']))==i['target_sha256']


def test_model_files_byte_identical_to_baseline():
    base=ROOT/'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/model'
    for rel in ('__init__.py','layers.py','model.py','utils.py'):
        assert (TREE/'model'/rel).read_bytes()==(base/rel).read_bytes()
