import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K

def _graph(edges,n):
    r=[]; c=[]
    for u,v in edges: r += [u,v]; c += [v,u]
    return sparse.csr_matrix((np.ones(len(r)),(r,c)),shape=(n,n))

def _edges(a):
    return np.repeat(np.arange(a.shape[0]),np.diff(a.indptr)), a.indices

def test_forman_path_edge_is_nonpositive_and_clique_edge_positive():
    path=_graph([(0,1),(1,2),(2,3)],4); a=K.GW.motif_matrix(path)[0]; r,c=_edges(a)
    f=K.forman_curvature(path,r,c)
    assert np.any(f <= 0)
    tri=_graph([(0,1),(1,2),(0,2)],3); a=K.GW.motif_matrix(tri)[0]; r,c=_edges(a)
    f=K.forman_curvature(tri,r,c)
    assert np.all(f > 0)

def test_all_closed_graph_has_unit_spherical_kernel():
    tri=_graph([(0,1),(1,2),(0,2)],3); a=K.GW.motif_matrix(tri)[0]; r,c=_edges(a)
    gate=(K.forman_curvature(tri,r,c) <= 0).astype(float)
    assert np.all(gate == 0)
    sph=K._gated_sph_kernel(np.ones_like(gate),0.2,(0.5,1.0),gate)
    assert np.allclose(sph,1.0)

def test_gate_off_is_one_and_gate_on_is_the_two_scale_kernel():
    d=np.linspace(0,3,20); beta=0.2; sig=(0.5,1.0)
    off=K._gated_sph_kernel(d,beta,sig,np.zeros_like(d))
    on=K._gated_sph_kernel(d,beta,sig,np.ones_like(d))
    ref=1+beta*(0.5*np.exp(-d*d/(2*sig[1]**2))+0.5*np.exp(-d*d/(2*sig[0]**2)))
    assert np.allclose(off,1); assert np.max(np.abs(on-ref)) < 1e-12

def test_real_graph_audit_is_not_above_the_579_kernel():
    import json
    root=TREE.parents[1]
    identity=json.loads((root/'results/research/issue650/graphwedge_formangate_identity.json').read_text())
    base=json.loads((root/'results/research/issue579/graphwedge_target_identity.json').read_text())
    assert identity['kernel_sph_min'] <= base['kernel_sph_min'] + 1e-12
    assert identity['kernel_sph_max'] <= base['kernel_sph_max'] + 1e-12
    assert identity['kernel_weight_mean'] <= base['kernel_weight_mean'] + 1e-12
