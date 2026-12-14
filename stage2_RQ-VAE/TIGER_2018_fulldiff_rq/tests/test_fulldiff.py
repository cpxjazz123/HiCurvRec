"""Issue #1197: whole-graph diffusion keeps every original edge."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse
HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE))
import fulldiff as FD
import graphcoord as GC
HOST=HERE.parents[1]/'assets/behavior_graph_2018/undirected.npz'
pytestmark=pytest.mark.skipif(not HOST.is_file(), reason='host graph absent')

def _graph(edges,n):
    r=[u for u,v in edges]; c=[v for u,v in edges]
    m=sparse.csr_matrix((np.ones(len(r)),(r,c)),shape=(n,n)); return (m+m.T).tocsr()

def test_dangling_edges_are_kept_in_diffusion():
    g=_graph([(0,1),(1,2),(2,3),(3,0),(0,4)],5)
    s,_,degree=GC.diffusion_matrix(g)
    assert degree[4]>0
    assert s[0,4]>0 and s[4,0]>0 and s[0,4]==s[4,0]

def test_normalized_diffusion_is_symmetric():
    g=_graph([(0,1),(1,2),(2,0),(2,3)],4)
    s,_,degree=GC.diffusion_matrix(g)
    assert (s-s.T).nnz==0
    scale=sparse.diags(1.0/np.sqrt(degree))
    assert np.allclose((scale @ g @ scale).toarray(), s.toarray())

def test_build_preserves_all_valid_nodes_and_target_identity():
    g=_graph([(0,1),(1,2),(2,3),(3,0),(0,4)],5)
    arr=FD.build_arrays(g,np.arange(5))
    assert int(arr['valid'].sum())==5
    t=GC.GraphTarget.__new__(GC.GraphTarget)
    # target schema is checked by GraphTarget on the host product below.

def test_host_target_matches_pinned_identity():
    target_path=HERE.parents[1].joinpath(*FD.TARGET_REL)
    stats=json.loads((HERE.parents[1]/'results/research/issue1197/full_graph_stats.json').read_text())
    assert FD.sha256(target_path)==FD.TARGET_SHA256==stats['target_sha256']
    target=GC.GraphTarget(target_path)
    assert target.digest==stats['target_digest']
    assert int(target.valid.sum())==stats['valid_nodes']
