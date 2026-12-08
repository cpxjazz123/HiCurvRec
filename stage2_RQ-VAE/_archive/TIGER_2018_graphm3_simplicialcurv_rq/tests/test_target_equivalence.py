from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphm3 as GM3
import simplicial_m3 as S


def test_real_graph_zero_lambda_equals_graphm3_build_arrays():
    graph = S.GC.load_adjacency(ROOT.joinpath(*S.GC.GRAPH_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*S.GC.ITEMS_REL), allow_pickle=False), dtype=np.int64)
    got, identity = S.build_target(graph, ids, lambda_override=0.0)
    base = GM3.build_arrays(graph, ids)
    assert identity["zero_curve_exact"] is True
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(base[key])), key
