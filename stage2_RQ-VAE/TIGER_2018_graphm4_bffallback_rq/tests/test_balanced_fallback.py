"""Issue #1196: Balanced Forman bottlenecks and matched train-only backfill."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parents[1]; sys.path.insert(0,str(HERE))
import balanced_fallback as B
import graphcoord as GC

def _graph(edges,n):
    r=[u for u,v in edges]+[v for u,v in edges]; c=[v for u,v in edges]+[u for u,v in edges]
    return sparse.csr_matrix((np.ones(len(r)),(r,c)),shape=(n,n)).tocsr()

def test_bridge_has_negative_curvature_and_dense_triangle_positive():
    g=_graph([(0,1),(0,6),(0,7),(1,8),(1,9),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)],10)
    c=B.balanced_forman_curvature(g)
    assert c[(0,1)] < 0.0
    assert c[(2,3)] > 0.0 and c[(3,4)] > 0.0

def test_low_curvature_selects_bridge_not_dense_triangle():
    g=_graph([(0,1),(0,6),(0,7),(1,8),(1,9),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)],10)
    c=B.balanced_forman_curvature(g); filtered=set(c)
    low=B.low_curvature_edges(c,filtered,quantile=0.25)
    assert (0,1) in low and (2,3) not in low

def test_heldout_support_uses_only_last_training_row_per_user():
    frame=pd.DataFrame({"user":[0,0,1,1],"history":[[0],[0,1],[2],[2,3]],"target":[1,2,3,4]})
    s=B.heldout_support(frame)
    assert s=={(1,2):1,(3,4):1}

def test_groups_match_backfill_count_and_uniform_weights():
    g=_graph([(0,1),(1,2),(2,3),(3,0),(0,4),(4,5),(5,1)],6)
    c=B.balanced_forman_curvature(g)
    support={(0,4):5,(4,5):4,(5,1):3}
    groups,meta=B.build_groups(g,c,support,backfill_edges=3)
    assert meta['k']>=0 and len(meta['group2_edges'])==len(meta['group3_edges'])==meta['k']
    assert meta['weights_group2']==meta['weights_group3']==[1.0]*meta['k']
    for name in ('group2','group3'):
        m=groups[name]; assert (m-m.T).nnz==0 and np.all(m.diagonal()==0)
        assert np.all(m.data>0)

def test_host_group_stats_and_group3_target_are_hash_bound():
    stats_path=ROOT/'results/research/issue1196/groups_stats.json'
    if not stats_path.is_file(): pytest.skip('host groups not built')
    stats=json.loads(stats_path.read_text()); assert stats['same_backfill_count']; assert stats['same_weight_distribution']
    target=ROOT/'results/research/issue1196/group3_coords.npz'
    import hashlib, bftarget as BT
    assert hashlib.sha256(target.read_bytes()).hexdigest()==BT.TARGET_SHA256
    assert GC.GraphTarget(target).digest==stats['groups']['group3']['target_digest']
