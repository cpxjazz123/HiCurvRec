import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT))
import rerank  # noqa: E402


def _data():
    graph = rerank.load_graph()
    return graph, rerank.load_dump(graph=graph)


def test_sign_flip_is_detected():
    graph, data = _data()
    observed, _ = rerank.rerank_hits(
        data['items'], data['real'], data['edge_idx'], data['target'], graph['edge_values'])
    flipped, _ = rerank.rerank_hits(
        data['items'], data['real'], data['edge_idx'], data['target'], -graph['edge_values'])
    assert observed == 2135
    assert flipped == 2132
    assert flipped != observed


def test_removing_all_edges_is_identity():
    graph, data = _data()
    empty = np.full_like(data['edge_idx'], -1)
    hits, _ = rerank.rerank_hits(
        data['items'], data['real'], empty, data['target'], graph['edge_values'])
    assert hits == 2136


def test_fallback_mask_change_is_detected():
    graph, data = _data()
    observed, _ = rerank.rerank_hits(
        data['items'], data['real'], data['edge_idx'], data['target'], graph['edge_values'])
    all_real = np.ones_like(data['real'])
    mutated_edges = data['edge_idx'].copy()
    mutated_edges[~data['real']] = 0
    mutated, _ = rerank.rerank_hits(
        data['items'], all_real, mutated_edges, data['target'], graph['edge_values'])
    assert observed == 2135
    assert mutated == 2138
    assert mutated != observed
