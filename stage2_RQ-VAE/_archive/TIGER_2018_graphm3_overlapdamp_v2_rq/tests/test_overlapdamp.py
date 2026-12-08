import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel_m3 as K

def _edges(a):
    rows=np.repeat(np.arange(a.shape[0]), np.diff(a.indptr)); return rows, a.indices

def _ring(n=16):
    rr=[]; cc=[]
    for i in range(n):
        for d in (1,2):
            j=(i+d)%n; rr += [i,j]; cc += [j,i]
    return sparse.csr_matrix((np.ones(len(rr)), (rr,cc)), shape=(n,n))

def test_phi_zero_is_exactly_the_m3_two_scale_kernel():
    d=np.linspace(0.0, 4.0, 101); beta=0.09522475070322134; sig=(1.0,1.2)
    got=K._sph_kernel(d, beta, sig, np.zeros_like(d))
    ref=1.0+beta*(0.5*np.exp(-d*d/(2*sig[1]**2))+0.5*np.exp(-d*d/(2*sig[0]**2)))
    assert np.max(np.abs(got-ref)) < 1e-12

def test_positive_phi_damps_strictly_to_at_least_one():
    d=np.linspace(0.01, 4.0, 101); beta=0.09522475070322134; sig=(1.0,1.2)
    base=K._sph_kernel(d, beta, sig, np.zeros_like(d))
    for phi in (0.05, 0.5, 1.0):
        got=K._sph_kernel(d, beta, sig, np.full_like(d, phi))
        assert np.all(got >= 1.0) and np.all(got < base)
    assert np.allclose(K._sph_kernel(d, beta, sig, np.ones_like(d)), 1.0)

def test_jaccard_clears_self_loops_and_stays_in_unit_interval():
    a=_ring(); b=a.copy(); b.setdiag(1.0); b.eliminate_zeros()
    r,c=_edges(a); dirty=K._jaccard_phi(b,r,c); clean=K._jaccard_phi(a,r,c)
    assert np.allclose(dirty, clean); assert np.all(dirty >= 0) and np.all(dirty <= 1)

def test_real_graph_audit_is_not_above_the_m3_base_kernel():
    import json
    root=TREE.parents[1]
    identity=json.loads((root/'results/research/issue648/graphm3_overlapdamp_v2_identity.json').read_text())
    base=json.loads((root/'results/research/issue579/graphm3_target_identity.json').read_text())
    assert identity['kernel_sph_min'] <= base['kernel_sph_min'] + 1e-12
    assert identity['kernel_sph_max'] <= base['kernel_sph_max'] + 1e-12
    assert identity['kernel_weight_mean'] <= base['kernel_weight_mean'] + 1e-12
