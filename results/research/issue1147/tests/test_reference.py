import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT))
import reference  # noqa: E402
import rerank  # noqa: E402


def test_centered_borda_promotes_positive_and_demotes_negative():
    items = [10, 11, 12]
    prior = [-3.0, 3.0, 0.0]
    order, borda = reference.order_row(items, [0, 1, 2], [True, True, True], prior)
    assert order == [11, 10, 12]
    assert borda == [1.0, -1.0, 0.0]


def test_no_edge_rows_are_identity():
    graph = rerank.load_graph()
    data = rerank.load_dump(graph=graph)
    empty = np.full_like(data['edge_idx'], -1)
    hits, _ = rerank.rerank_hits(data['items'], data['real'], empty, data['target'], graph['edge_values'])
    assert hits == rerank.baseline_hits(data['items'], data['target']) == 2136


def test_fallback_slots_cannot_be_promoted():
    items = np.arange(20, dtype=np.int64)[None, :]
    real = np.zeros((1, 20), dtype=bool)
    real[0, :10] = True
    edge_idx = np.full((1, 20), -1, dtype=np.int32)
    # target is fallback slot 15; real candidates must occupy top-10.
    hits, _ = rerank.rerank_hits(items, real, edge_idx, np.asarray([15]), np.zeros(1))
    assert hits == 0
    # target is real slot 0; fallback pinning cannot remove it.
    hits, _ = rerank.rerank_hits(items, real, edge_idx, np.asarray([0]), np.zeros(1))
    assert hits == 1


def test_reference_matches_vectorized_on_full_frozen_dump():
    graph = rerank.load_graph()
    data = rerank.load_dump(graph=graph)
    observed, hit = rerank.rerank_hits(
        data['items'], data['real'], data['edge_idx'], data['target'], graph['edge_values'])
    ref_hits = 0
    for i in range(data['n']):
        prior = []
        for j in range(20):
            idx = int(data['edge_idx'][i, j])
            prior.append(float(graph['edge_values'][idx]) if idx >= 0 and data['real'][i, j] else None)
        order, _ = reference.order_row(data['items'][i], list(range(20)), data['real'][i], prior)
        ref_hits += int(data['target'][i] in order[:10])
        assert bool(data['target'][i] in order[:10]) == bool(hit[i])
    assert ref_hits == observed == 2135


def test_control_permutation_preserves_each_degree_stratum():
    values = np.asarray([1.0, 2.0, 3.0, 4.0])
    strata = np.asarray([0, 0, 1, 1])
    perm = rerank.permute_within_strata(values, strata, np.random.default_rng(42))
    for sid in (0, 1):
        idx = strata == sid
        assert sorted(perm[idx].tolist()) == sorted(values[idx].tolist())
