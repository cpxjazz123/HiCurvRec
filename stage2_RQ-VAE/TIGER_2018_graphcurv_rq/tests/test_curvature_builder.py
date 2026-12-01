import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "results/research/issue397"))
import build_curvature as B  # noqa: E402


def _adjacency(edges):
    adjacency = [dict() for _ in range(max(max(e) for e in edges) + 1)]
    for a, b in edges:
        adjacency[a][b] = 1.0
        adjacency[b][a] = 1.0
    return adjacency


def test_two_edge_path_has_hand_computable_w1():
    adjacency = _adjacency([(0, 1), (1, 2)])
    supports = B.build_supports(adjacency)
    assert B.wasserstein(supports[0], supports[1], adjacency) == 0.5
    assert B.wasserstein(supports[1], supports[2], adjacency) == 0.5


def test_supports_are_deterministic_and_ties_use_item_id():
    adjacency = _adjacency([(0, 3), (0, 2), (0, 1)])
    supports = B.build_supports(adjacency)
    nodes, masses = supports[0]
    assert nodes.tolist() == [0, 1, 2, 3]
    assert np.allclose(masses, [0.5, 0.5 / 3, 0.5 / 3, 0.5 / 3])


def test_support_truncates_to_eight_neighbours():
    adjacency = _adjacency([(0, i) for i in range(1, 12)])
    nodes, _ = B.build_supports(adjacency)[0]
    assert len(nodes) == 9


def test_truncated_distance_is_symmetric_and_capped_at_three():
    adjacency = _adjacency([(0, 1), (1, 2), (2, 3), (3, 4)])
    for a in range(5):
        for b in range(5):
            assert B.truncated_distance(a, b, adjacency) == B.truncated_distance(b, a, adjacency)
            assert 0 <= B.truncated_distance(a, b, adjacency) <= 3


def test_neighbour_mass_is_proportional_to_frozen_edge_weight():
    adjacency = [{1: 3.0, 2: 1.0}, {0: 3.0}, {0: 1.0}]
    nodes, masses = B.build_supports(adjacency)[0]
    assert nodes.tolist() == [0, 1, 2]
    assert np.allclose(masses, [0.5, 0.375, 0.125])
    assert abs(float(masses.sum()) - 1.0) < 1e-12


def test_equal_weights_degenerate_to_uniform_neighbour_mass():
    adjacency = [{1: 1.0, 2: 1.0}, {0: 1.0}, {0: 1.0}]
    _, masses = B.build_supports(adjacency)[0]
    assert np.allclose(masses, [0.5, 0.25, 0.25])


def test_unequal_star_has_hand_computable_w1():
    adjacency = [{1: 3.0, 2: 1.0}, {0: 3.0}, {0: 1.0}]
    supports = B.build_supports(adjacency)
    assert abs(B.wasserstein(supports[0], supports[1], adjacency) - 0.25) < 1e-12
