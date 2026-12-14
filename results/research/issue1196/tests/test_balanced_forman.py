"""Issue #1196: Balanced Forman bottleneck and matched-group unit tests."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import balanced_forman as BF  # noqa: E402

def _undirected(edges,n):
    r=[u for u,v in edges]+[v for u,v in edges]; c=[v for u,v in edges]+[u for u,v in edges]
    return sparse.csr_matrix((np.ones(len(r)),(r,c)),shape=(n,n))

def _bridge_and_dense():
    # Triangle 0-2-3-0 -- bridge 0-1 -- triangle 1-4-5-1.
    return _undirected([(0,2),(2,3),(3,0),(0,1),(1,4),(4,5),(5,1)],6)

def test_low_curvature_bridge_is_a_candidate():
    cur=BF.balanced_forman_curvature(_bridge_and_dense())
    assert cur[(0,1)] < 0.0
    assert (0,1) in BF.candidate_bottlenecks(cur)
    # A triangle edge has a bypass and must not be a bridge candidate.
    assert cur[(0,2)] > cur[(0,1)]

def test_matched_groups_have_equal_backfill_count_and_weight():
    graph=_undirected([(0,1),(1,2),(2,3),(3,0),(3,4),(4,5)],6)
    support={(3,4): 9, (4,5): 1}
    cur={(3,4): 0.5, (4,5): -1.0}
    result=BF.build_groups_from_support(graph,support,curvature=cur,weight=0.25)
    s2=result["stats"]["group2"]; s3=result["stats"]["group3"]
    assert result["matched_backfill_edge_count"] == 1
    assert s2["backfill_edge_count"] == s3["backfill_edge_count"] == 1
    assert s2["backfill_weight_histogram"] == s3["backfill_weight_histogram"]
    assert s2["edges_undirected"] == s3["edges_undirected"] == s2["edges_undirected"]
    assert result["backfill"]["group2"] == [(3,4)]
    assert result["backfill"]["group3"] == [(4,5)]
    for name,matrix in result["matrices"].items():
        assert (matrix-matrix.T).nnz == 0
        assert np.all(matrix.diagonal() == 0.0), name

def test_group1_has_no_backfill():
    graph=_undirected([(0,1),(1,2),(2,3),(3,0),(3,4)],5)
    result=BF.build_groups_from_support(graph,{(3,4):1},curvature={(3,4):-1.0})
    assert result["stats"]["group1"]["backfill_edge_count"] == 0
    assert result["stats"]["group2"]["backfill_edge_count"] == result["stats"]["group3"]["backfill_edge_count"]

def test_only_train_parquet_is_accepted_for_holdout(tmp_path):
    fake=tmp_path/"valid.parquet"; fake.write_bytes(b"")
    with pytest.raises(ValueError, match="train.parquet"):
        BF.holdout_transitions(fake)
    fake2=tmp_path/"test.parquet"; fake2.write_bytes(b"")
    with pytest.raises(ValueError, match="train.parquet"):
        BF.holdout_transitions(fake2)

def test_real_group_receipt_is_hash_bound():
    path=ROOT/"results/research/issue1196/groups.json"
    if not path.is_file(): pytest.skip("real group artifact not built")
    data=json.loads(path.read_text()); assert data["used_validation"] is False and data["used_test"] is False
    assert data["stats"]["group2"]["backfill_edge_count"] == data["stats"]["group3"]["backfill_edge_count"]
    assert data["stats"]["group2"]["backfill_weight_histogram"] == data["stats"]["group3"]["backfill_weight_histogram"]
    assert data["stats"]["group2"]["weight_sum"] == data["stats"]["group3"]["weight_sum"]
