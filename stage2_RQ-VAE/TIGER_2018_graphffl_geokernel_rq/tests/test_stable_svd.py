"""Issue #751: near-degenerate SVD subspaces are canonicalised deterministically."""
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import graphcoord as GC

def _matrix(eps):
    # Two exactly degenerate 2-D blocks plus one isolated direction.
    return sparse.diags([1.0+eps,1.0,1.0,1.0,0.5],format="csr")

def test_degenerate_subspace_is_invariant_to_tiny_perturbation():
    a=GC.truncated_svd(_matrix(0.0),rank=3)
    b=GC.truncated_svd(_matrix(1e-8),rank=3)
    ua=a/np.linalg.norm(a,axis=0,keepdims=True)
    ub=b/np.linalg.norm(b,axis=0,keepdims=True)
    cos=np.linalg.svd(ua.T@ub,compute_uv=False)
    assert cos.min()>0.999999

def test_sign_rule_is_largest_abs_positive():
    a=GC.truncated_svd(_matrix(0.0),rank=3)
    for column in range(a.shape[1]):
        assert a[int(np.argmax(np.abs(a[:,column]))),column]>=0
