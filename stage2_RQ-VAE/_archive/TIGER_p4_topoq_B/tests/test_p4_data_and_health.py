"""Issue #219 CGV item 6: reject contaminated pools, graphs and collapsed runs.

The pool is only usable if every instance is a *strict* induced path on the one
canonical graph, the splits do not overlap, the graph is the file the metadata
describes, and the health monitor actually fires on the collapse shapes #217 hit.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import p4_topoq  # noqa: E402
from p4_topoq import (ARMS, ARM_VARIANT, PATH_EDGES, PATH_NONEDGES, EdgeSampler,  # noqa: E402
                      codeword_spacing, health_verdict, load_graph, load_p4)


@pytest.fixture(scope="module")
def graph():
    return load_graph()


def has_edge(adjacency, u: int, v: int) -> bool:
    return bool(adjacency[u, v] > 0)


def test_pool_is_strictly_induced(graph, request):
    adjacency, _ = graph
    nodes = load_p4("heldout")[:800]
    for instance in nodes:
        for i, j in PATH_EDGES:
            assert has_edge(adjacency, instance[i], instance[j]), (instance, i, j)
        for i, j in PATH_NONEDGES:
            assert not has_edge(adjacency, instance[i], instance[j]), (instance, i, j)
        assert len(set(instance.tolist())) == 4


def test_splits_do_not_overlap_in_any_order():
    train = {tuple(sorted(row.tolist())) for row in load_p4("train")}
    heldout = {tuple(sorted(row.tolist())) for row in load_p4("heldout")}
    assert train and heldout
    assert not (train & heldout), "an instance appears in both splits"


def test_graph_is_the_file_the_metadata_describes():
    metadata = json.loads((p4_topoq.GRAPH.parent / "metadata.json").read_text())
    recorded = metadata["outputs"]["graph.npz"]
    digest = hashlib.sha256(p4_topoq.GRAPH.read_bytes()).hexdigest()
    assert digest == recorded["sha256"], "graph.npz is not the recorded bytes"
    assert p4_topoq.GRAPH.stat().st_size == recorded["bytes"]


def test_arm_registry_is_the_pre_registered_five():
    assert ARMS == ("A", "B", "C", "D", "E")
    assert ARM_VARIANT in ARMS


def test_edge_sampler_returns_edges_and_non_edges(graph):
    adjacency, n_items = graph
    sampler = EdgeSampler(adjacency, n_items, 128, seed=7)
    pairs = sampler()
    assert pairs.shape == (256, 2)
    positives, negatives = pairs[:128], pairs[128:]
    for source, target in positives:
        assert has_edge(adjacency, int(source), int(target)), (source, target)
    for source, target in negatives:
        assert source != target
        assert not has_edge(adjacency, int(source), int(target)), (source, target)
    degrees = np.diff(adjacency.indptr)
    spread = np.abs(degrees[negatives[:, 0]] - degrees[negatives[:, 1]])
    random_spread = np.abs(degrees[negatives[:, 0]] - degrees[np.random.default_rng(0).integers(0, n_items, len(negatives))])
    assert np.median(spread) < np.median(random_spread), "negatives are not degree matched"


def _codebook(scale: float, n: int = 8, dim: int = 4) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(n, dim) * scale


def test_health_monitor_rejects_collapse():
    base = _codebook(1.0)
    initial = codeword_spacing(base)
    codes = np.stack([np.arange(24) % 8, np.zeros(24, dtype=np.int64)], 1)
    assert health_verdict(codes, base, initial)["spacing_ratio"] > 0.5
    with pytest.raises(RuntimeError, match="spacing"):
        health_verdict(codes, _codebook(0.01), initial)


def test_health_monitor_rejects_a_dominant_bucket():
    base = _codebook(1.0)
    initial = codeword_spacing(base)
    codes = np.zeros((24, 2), dtype=np.int64)
    with pytest.raises(RuntimeError, match="max bucket"):
        health_verdict(codes, base, initial)


def test_health_monitor_rejects_full_collision():
    base = _codebook(1.0)
    initial = codeword_spacing(base)
    codes = np.zeros((200, 2), dtype=np.int64)
    codes[:, 1] = np.arange(200) % 2
    with pytest.raises(RuntimeError, match="collision|max bucket"):
        health_verdict(codes, base, initial)
