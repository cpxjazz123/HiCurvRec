import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K

def _ring(n=16):
    rr=[]; cc=[]
    for i in range(n):
        for d in (1,2):
            j=(i+d)%n; rr += [i,j]; cc += [j,i]
    return sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(n,n))

def test_node_bandwidth_is_kth_incident_distance_and_symmetric():
    rows=np.array([0,1,0,1,2]); cols=np.array([1,0,2,2,1]); d=np.array([0.5,0.5,1.5,1.5,2.5])
    sigma,fb=K._node_bandwidths(d,rows,cols,3,2,9.0)
    assert np.allclose(sigma,[1.5,1.5,1.5]) and fb==0.0
    edge=K._edge_sigma(sigma,rows,cols)
    assert np.allclose(edge, np.sqrt(sigma[rows]*sigma[cols]))

def test_isolated_node_falls_back_to_global_fine_band():
    rows=np.array([0]); cols=np.array([1]); d=np.array([1.0])
    sigma,fb=K._node_bandwidths(d,rows,cols,4,3,7.0)
    assert np.allclose(sigma,[7,7,7,7]) and fb==1.0

def test_uniform_sigma_reduces_to_the_global_two_scale_kernel():
    d=np.linspace(0.0,4.0,101); sig=np.full_like(d,0.5); rho=2.0; beta=0.2
    got=K._sph_kernel(d,beta,sig,rho)
    ref=1.0+beta*(0.5*np.exp(-d*d/(2*(rho*0.5)**2))+0.5*np.exp(-d*d/(2*0.5**2)))
    assert np.max(np.abs(got-ref)) < 1e-12

def test_zero_curvature_is_unit_and_kernel_nonnegative():
    d=np.linspace(0,4,50); sig=np.linspace(0.5,1.0,50)
    assert np.allclose(K._sph_kernel(d,0.0,sig,1.5),1.0)
    assert np.all(K._hyp_kernel(d,0.3,sig,1.5) >= 0)

def test_real_graph_kernel_is_bounded():
    import json
    root=TREE.parents[1]
    identity=json.loads((root/'results/research/issue654/graphwedge_selftune_identity.json').read_text())
    assert identity['kernel_sph_min'] >= 1.0
    assert identity['kernel_sph_max'] <= 1.0 + identity['beta_plus'] + 1e-12
    assert 0.0 < identity['kernel_weight_mean'] <= 1.0 + identity['beta_plus'] + 1e-12
