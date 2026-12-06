import sys
from pathlib import Path
import numpy as np
from scipy import sparse
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import unified_template as T


def _graph(n=20):
    rows=[]; cols=[]
    for i in range(n):
        j=(i+1)%n
        rows.extend((i,j)); cols.extend((j,i))
        if i%4==0:
            j=(i+2)%n
            rows.extend((i,j)); cols.extend((j,i))
    return sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))


def test_zero_curvature_and_zero_gain_are_exactly_one():
    b=np.random.default_rng(0).uniform(0.01,3.0,(50,4))
    s=np.array([1.0,1.2,0.8,1.1])
    assert np.array_equal(T.unified_kernel(b,s,np.zeros(4),0.9),np.ones(50))
    assert np.array_equal(T.unified_kernel(b,s,np.array([.2,-.3,.4,.5]),0.0),np.ones(50))


def test_template_matches_v4_energy():
    rng=np.random.default_rng(7); b=rng.uniform(0.01,4.0,(200,4)); s=np.array([.44,.57,.52,.56]); c=np.array([.58,.42,.67,.50]); g=.9744
    got=T.unified_kernel(b,s,c,g)
    energy=np.sum(c*(1-(b/s)**2),axis=1)
    assert np.allclose(got,np.exp(g*np.tanh(energy)),atol=1e-15)


def test_grouped_v1_is_the_729_formula():
    dn=np.array([.2,2.0]); dp=np.array([2.0,.2]); g=.9878
    got=T.grouped_v1_kernel(dn,dp,1.0,1.0,g,0.5)
    ref=np.exp(g*0.5*np.tanh(dn**2-dp**2))
    assert np.allclose(got,ref,atol=1e-15)


def test_bounded_positive_and_symmetric_adjacency():
    rng=np.random.default_rng(3); b=rng.uniform(0.01,4,(100,4)); s=np.array([1.,1.2,.8,1.1]); c=np.array([-.4,.6,-.2,.3])
    k=T.unified_kernel(b,s,c,.9)
    assert np.all(k>=np.exp(-.9)-1e-12) and np.all(k<=np.exp(.9)+1e-12)
    a=_graph(20); rows=np.repeat(np.arange(20),np.diff(a.indptr)); cols=a.indices
    # synthetic distances per directed nonzero
    bd=np.random.default_rng(4).uniform(.01,3,(a.nnz,4))
    out=T.kernel_adjacency(a,bd,s,c,.9)
    assert (out-out.T).nnz==0 and np.all(out.diagonal()==0)


def test_entry_self_loop_removal():
    clean=_graph(20)
    s=np.array([1.,1.2,.8,1.1]); c=np.array([-.4,.6,-.2,.3])
    bd=np.random.default_rng(5).uniform(.01,3,(clean.nnz,4))
    dirty=clean.tolil(); dirty.setdiag(1.0); dirty=dirty.tocsr()
    out=T.kernel_adjacency(dirty,bd,s,c,.9)
    ref=T.kernel_adjacency(clean,bd,s,c,.9)
    assert np.all(out.diagonal()==0)
    assert np.allclose(out.toarray(),ref.toarray())
