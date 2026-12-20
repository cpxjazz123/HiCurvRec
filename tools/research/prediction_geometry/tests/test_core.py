from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from tools.research.prediction_geometry import core as C


def test_jsd_sparse_matches_dense_and_limits():
    items = np.array([10, 20], dtype=np.int64)
    counts = Counter({(10, 1): 1, (10, 2): 1, (20, 2): 1, (20, 3): 3})
    D_raw = C.jsd_distance_matrix(items, counts, vocab_size=4)
    dense = np.zeros((2, 4), dtype=np.float64)
    dense[0, 1] = 0.5
    dense[0, 2] = 0.5
    dense[1, 2] = 0.25
    dense[1, 3] = 0.75
    D_dense = C.jsd_distance_matrix_from_dense(dense)
    assert np.allclose(D_raw, D_dense, atol=1e-6)
    assert np.allclose(D_raw, D_raw.T)
    assert np.allclose(np.diag(D_raw), 0.0)
    # Disjoint and identical distributions.
    disjoint = np.array([[1.0, 0.0], [0.0, 1.0]])
    same = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert np.allclose(C.jsd_distance_matrix_from_dense(disjoint)[0, 1], 1.0)
    assert np.allclose(C.jsd_distance_matrix_from_dense(same)[0, 1], 0.0)


def test_smoothing_uses_global_marginal():
    items = np.array([0, 1], dtype=np.int64)
    counts = Counter({(0, 0): 3, (1, 1): 1})
    q = np.array([0.5, 0.5, 0.0])
    P = C.smoothed_probability_matrix(items, counts, q, mu=1.0, vocab_size=3)
    assert np.allclose(P[0], [0.875, 0.125, 0.0])
    assert np.allclose(P[1], [0.25, 0.75, 0.0])
    assert np.allclose(P.sum(axis=1), 1.0)


def test_gromov_delta_tree_and_four_point_metric():
    # Star tree: four-point sums are equal, delta = 0.
    tree = np.zeros((4, 4), dtype=np.float64)
    lengths = [1.0, 2.0, 3.0, 4.0]
    for i in range(4):
        for j in range(4):
            if i != j:
                tree[i, j] = lengths[i] + lengths[j]
    stats_tree = C.gromov_delta_stats(tree, samples=2000, top_k=4, seed=1)
    assert stats_tree["refined_max"] < 1e-9
    # A four-point metric with largest sum 3 and middle sum 2 -> delta = 0.5.
    metric = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(i + 1, 4):
            if abs(i - j) in (1, 3):
                value = 1.0
            else:
                value = 1.5
            metric[i, j] = metric[j, i] = value
    stats_metric = C.gromov_delta_stats(metric, samples=500, top_k=4, seed=1)
    assert abs(stats_metric["refined_max"] - 0.5) < 1e-9


def test_motif_weights_cycle_and_complete_graph():
    # 4-cycle: every edge belongs to one chordless C4; no P4/K1,3 induced.
    cycle = np.zeros((4, 4), dtype=np.float64)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        cycle[a, b] = cycle[b, a] = 1.0
    weights = C.motif_edge_weights(csr_matrix(cycle))
    assert set(weights) == set(C.MOTIF_NAMES)
    assert np.allclose(weights["C4"].toarray(), cycle)
    assert np.count_nonzero(weights["P4"].toarray()) == 0
    assert np.count_nonzero(weights["K1,3"].toarray()) == 0
    # Complete graph contains none of the induced 4-node motifs.
    complete = np.ones((4, 4), dtype=np.float64) - np.eye(4)
    weights_k4 = C.motif_edge_weights(csr_matrix(complete))
    for name in C.MOTIF_NAMES:
        assert np.count_nonzero(weights_k4[name].toarray()) == 0


def test_support_and_heldout_separation():
    out = Counter({0: 4, 1: 2})
    assert C.support_items(out, 2).tolist() == [0, 1]
    # Construct a distance matrix where held-out pair (0,1) is closer.
    D = np.array(
        [
            [0.0, 0.2, 1.0, 1.0],
            [0.2, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    items = np.array([0, 1, 2, 3], dtype=np.int64)
    result = C.heldout_pair_separation(
        D, items, np.array([0, 1]), np.array([1, 0]), bootstrap_samples=50
    )
    assert result["n_events"] == 2
    assert result["n_unique_pairs"] == 2
    assert result["mean_anchor_other_minus_pair"] > 0.5
    assert result["mean_pair_distance_percentile"] < 0.2
