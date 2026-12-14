"""Issue #1196: Balanced Forman bottlenecks and matched train-only backfill."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parents[1]; sys.path.insert(0,str(HERE))
HOST_STATS=ROOT/'results/research/issue1196/groups_stats.json'
import balanced_fallback as B
import graphcoord as GC

def _graph(edges,n):
    r=[u for u,v in edges]+[v for u,v in edges]; c=[v for u,v in edges]+[u for u,v in edges]
    return sparse.csr_matrix((np.ones(len(r)),(r,c)),shape=(n,n)).tocsr()

def test_curvature_exact_values_for_c4_triangle_and_bridge():
    c4=_graph([(0,1),(1,2),(2,3),(3,0)],4)
    tri=_graph([(0,1),(1,2),(2,0)],3)
    bridge=_graph([(0,1),(0,2),(0,3),(1,4),(1,5)],6)
    assert B.balanced_forman_curvature(c4)[(0,1)] == pytest.approx(0.0)
    assert B.balanced_forman_curvature(tri)[(0,1)] == pytest.approx(0.5)
    assert B.balanced_forman_curvature(bridge)[(0,1)] == pytest.approx(-4.0/3.0)

def test_low_curvature_selects_bridge_not_dense_triangle():
    g=_graph([(0,1),(0,6),(0,7),(1,8),(1,9),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)],10)
    c=B.balanced_forman_curvature(g); filtered=set(c)
    low=B.low_curvature_edges(c,filtered,quantile=0.25)
    assert (0,1) in low and (2,3) not in low

def test_construction_graph_excludes_support_and_evaluation_edges():
    frame=pd.DataFrame({"user":[0,0,0,1,1,1],
        "history":[[0],[0,1],[0,1,2],[3],[3,4],[3,4,5]],
        "target":[1,2,3,4,5,6]})
    support,evaluation=B.temporal_splits(frame)
    graph=B.construction_graph(frame,7)
    assert not (B.edge_set(graph) & (set(support)|set(evaluation)))


def test_temporal_splits_use_disjoint_train_slices():
    frame=pd.DataFrame({"user":[0,0,1,1],"history":[[0],[0,1],[2],[2,3]],"target":[1,2,3,4]})
    support,evaluation=B.temporal_splits(frame)
    assert support=={(0,1):1,(2,3):1}
    assert evaluation=={(1,2):1,(3,4):1}
    assert not (set(support) & set(evaluation))

def test_temporal_splits_keep_frozen_row_order():
    frame=pd.DataFrame({"user":[0,0,0],"history":[[0],[0,1,2,3],[0,1]],"target":[1,4,2]})
    support,evaluation=B.temporal_splits(frame)
    assert support=={(3,4):1}
    assert evaluation=={(1,2):1}
    assert not (set(support) & set(evaluation))

def test_construction_graph_excludes_reserved_edges():
    frame=pd.DataFrame({"user":[0,0,0],"history":[[0],[0,1,2,3],[0,1]],"target":[1,4,2]})
    support,evaluation=B.temporal_splits(frame)
    graph=B.construction_graph(frame,5)
    assert (0,1) in B.edge_set(graph)
    assert not ((set(support)|set(evaluation)) & B.edge_set(graph))

def test_construction_graph_rejects_unkeyed_frame():
    with pytest.raises(ValueError, match="user column"):
        B.construction_graph(pd.DataFrame({"history":[[0]],"target":[1]}),2)

def test_groups_have_nonempty_matched_backfill_and_drop_zero_support():
    g=_graph([(0,1),(1,2),(2,3),(3,0),(4,6),(4,8),(6,9),(5,7),(5,10),(7,11)],12)
    c=B.balanced_forman_curvature(g)
    support={(4,6):5,(5,7):4}
    groups,meta=B.build_groups(g,c,support,backfill_edges=256)
    assert meta['k']==2
    assert len(meta['group2_edges'])==len(meta['group3_edges'])==2
    assert (4,8) not in meta['group2_edges'] and (4,8) not in meta['group3_edges']
    assert meta['weights_group2']==meta['weights_group3']==[1.0,1.0]
    base_edges=B.edge_set(groups['group1'])
    for name, selected in (('group2',meta['group2_edges']),('group3',meta['group3_edges'])):
        m=groups[name]; assert (m-m.T).nnz==0 and np.all(m.diagonal()==0)
        assert B.edge_set(m)-base_edges == selected
        for u,v in selected:
            assert m[u,v] == 1.0 and m[v,u] == 1.0

@pytest.mark.skipif(not HOST_STATS.is_file(), reason='host groups not built')
def test_host_groups_have_nonempty_event_level_backfill():
    stats=json.loads(HOST_STATS.read_text())
    assert stats['k'] > 0
    assert stats['group2_backfill'] == stats['group3_backfill'] == stats['k']
    assert stats['support_edges_in_construction'] > 0
    assert stats['evaluation_edges_in_construction'] > 0
    assert stats['evaluation_pairs'] < stats['evaluation_raw_pairs']

@pytest.mark.skipif(not HOST_STATS.is_file(), reason='host groups not built')
def test_host_group_stats_and_group3_target_are_hash_bound():
    stats_path=HOST_STATS
    stats=json.loads(stats_path.read_text()); assert stats['same_backfill_count']; assert stats['same_weight_distribution']
    target=ROOT/'results/research/issue1196/group3_coords.npz'
    import hashlib, bftarget as BT
    assert hashlib.sha256(target.read_bytes()).hexdigest()==BT.TARGET_SHA256
    assert GC.GraphTarget(target).digest==stats['groups']['group3']['target_digest']

def test_temporal_splits_tie_breaker_is_train_row_order():
    frame=pd.DataFrame({"user":[0,0,0,1,1,1],
        "history":[[0],[1],[1,2],[4],[5],[5,6]],
        "target":[1,2,3,5,6,7]})
    support,evaluation=B.temporal_splits(frame)
    assert support=={(1,2):1,(5,6):1}
    assert evaluation=={(2,3):1,(6,7):1}
    assert not (set(support)&set(evaluation))

def test_candidate_builder_uses_event_level_construction():
    import build_issue1196 as BI
    src=(HERE/'build_issue1196.py').read_text()
    assert 'construction_graph(train' in src
    assert 'GC.load_adjacency' not in src
    assert 'excluded_slice_edges' not in src
    assert 'evaluation_raw_pairs' in src
    assert BI.build_payload


@pytest.mark.skipif(not HOST_STATS.is_file(), reason='host groups not built')
def test_main_entry_k_is_positive_and_groups_differ():
    result = json.loads(HOST_STATS.read_text())
    assert result['k'] > 0
    assert result['group2_backfill'] == result['group3_backfill'] == result['k']
    assert result['support_edges_in_construction'] > 0
    assert result['groups']['group2']['graph']['edges_undirected'] > result['groups']['group1']['graph']['edges_undirected']
    assert result['groups']['group3']['graph']['edges_undirected'] > result['groups']['group1']['graph']['edges_undirected']


def test_build_main_writes_groups_and_hashes(tmp_path, monkeypatch):
    import build_issue1196 as BI
    (tmp_path/'assets/behavior_graph_2018').mkdir(parents=True)
    np.save(tmp_path/'assets/behavior_graph_2018/item_ids.npy', np.arange(7))
    (tmp_path/'results/stage0_build_parquet_2018').mkdir(parents=True)
    pd.DataFrame({"user":[0,0,0,1,1,1],
                  "history":[[0],[0,1],[0,1,2],[3],[3,4],[3,4,5]],
                  "target":[1,2,3,4,5,6]}).to_parquet(
                      tmp_path/'results/stage0_build_parquet_2018/train.parquet')
    monkeypatch.setattr(BI.GC, 'repo_root', lambda: tmp_path)
    class T:
        digest='test-digest'
        valid=np.ones(7, dtype=bool)
        coords=np.zeros((7,2), dtype=np.float32)
    monkeypatch.setattr(BI.GC, 'GraphTarget', lambda path: T())
    monkeypatch.setattr(BI.B, 'build_target', lambda graph, items: {'x': np.asarray([1])})
    assert BI.main() == 0
    out=tmp_path/'results/research/issue1196'
    stats=json.loads((out/'groups_stats.json').read_text())
    for name in ('group1','group2','group3'):
        for kind in ('graph','coords'):
            p=out/f'{name}_{kind}.npz'
            assert p.is_file()
        assert stats['groups'][name]['graph_sha256'] == __import__('hashlib').sha256((out/f'{name}_graph.npz').read_bytes()).hexdigest()
        assert stats['groups'][name]['target_sha256'] == __import__('hashlib').sha256((out/f'{name}_coords.npz').read_bytes()).hexdigest()
