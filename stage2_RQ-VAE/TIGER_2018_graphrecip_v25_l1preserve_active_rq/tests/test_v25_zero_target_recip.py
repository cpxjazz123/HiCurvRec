"""Issue #1060: zero-curvature Phase 1 identity and v25 ON target identity."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
ROOT = TREE.parents[1]

import graphrecip as GM3  # noqa: E402
import graphcoord as GC  # noqa: E402
import v25_edgeweight as EW  # noqa: E402


def _frozen():
    path = ROOT / "results" / "research" / "issue956" / "graphrecip_k64_base_coords.npz"
    with np.load(path, allow_pickle=False) as data:
        return path, {key: np.array(data[key], copy=True) for key in data.files}


def test_zero_curvature_target_is_bitwise_phase1(tmp_path):
    frozen, reference = _frozen()
    target, identity = EW.build_v25_target(
        frozen_path=frozen, graph=None,
        base_build=lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("zero branch built a target")),
        target_cls=GM3.RecipTarget, zero_target_cls=GC.GraphTarget,
        on_target_path=tmp_path / "unused.npz", seed=42, rank=32,
        curvatures=np.zeros(len(reference["valid"])), gain=1.0)
    assert identity["branch"] == "OFF"
    assert identity["kernel_local_all_one"] is True
    assert target.digest == str(reference["content_digest"].item())
    assert np.array_equal(target.raw, reference["raw"].astype(np.float64))
    assert np.array_equal(target.coords, reference["coords"].astype(np.float64))


def test_on_target_is_non_degenerate_and_has_both_edge_classes(tmp_path):
    frozen, reference = _frozen()
    graph = GC.load_adjacency(ROOT / "assets" / "behavior_graph_2018" / "undirected.npz")
    binarized = GM3.build_arrays(graph, reference["item_ids"], seed=42, rank=32)
    target, identity = EW.build_v25_target(
        frozen_path=frozen, graph=graph,
        base_build=GM3.build_arrays, target_cls=GM3.RecipTarget,
        zero_target_cls=GC.GraphTarget,
        on_target_path=tmp_path / "v25_target.npz", seed=42, rank=32)
    assert identity["branch"] == "ON"
    assert identity["kernel_active"] is True
    assert identity["kernel_local_all_one"] is True
    assert identity["local_edges"] > 0
    assert identity["long_range_edges"] > 0
    assert identity["local_edges"] + identity["long_range_edges"] == graph.nnz
    assert 0.0 < identity["local_share"] < 1.0
    assert identity["target_digest"] != identity["frozen_digest"]
    # The v24-style base builder binarises the graph; v25 must not silently
    # reduce to that inert target.
    assert identity["target_digest"] != str(binarized["content_digest"].item())
    assert Path(identity["target_path"]).is_file()
    assert target.digest == identity["target_digest"]
    assert target.coverage > 0.0
