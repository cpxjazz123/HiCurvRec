"""Math tests for MotifGraphSID motif counting, diffusion, labels and teacher."""
from __future__ import annotations

import itertools
from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402


def _classify_induced(adjacency: np.ndarray, vertices):
    degree = {vertex: 0 for vertex in vertices}
    edges = []
    for left, right in itertools.combinations(vertices, 2):
        if adjacency[left, right]:
            degree[left] += 1
            degree[right] += 1
            edges.append((left, right))
    count = len(edges)
    degrees = sorted(degree.values())
    if count == 3 and degrees == [1, 1, 2, 2]:
        return "P4", edges
    if count == 3 and degrees == [1, 1, 1, 3]:
        return "K1,3", edges
    if count == 4 and degrees == [2, 2, 2, 2]:
        return "C4", edges
    return None, edges


def _brute_motif_weights(adjacency: np.ndarray) -> dict[str, np.ndarray]:
    n = adjacency.shape[0]
    weights = {name: np.zeros((n, n), dtype=np.int64) for name in M.MOTIF_NAMES}
    for vertices in itertools.combinations(range(n), 4):
        name, edges = _classify_induced(adjacency, vertices)
        if name is None:
            continue
        for left, right in edges:
            weights[name][left, right] += 1
            weights[name][right, left] += 1
    return weights


def test_motif_edge_weights_match_exhaustive_enumeration():
    rng = np.random.default_rng(7)
    for n in (4, 5, 6):
        for probability in (0.25, 0.5, 0.7):
            for _ in range(8):
                upper = (rng.random((n, n)) < probability).astype(np.int8)
                adjacency = np.triu(upper, 1)
                adjacency = adjacency + adjacency.T
                got = M.motif_edge_weights(adjacency)
                want = _brute_motif_weights(adjacency)
                for name in M.MOTIF_NAMES:
                    assert np.array_equal(got[name].toarray().astype(np.int64), want[name])


def test_diffusion_is_row_normalised_off_diagonal_and_zero_rows_stay_zero():
    # Weighted path 0-1-2 plus isolated node 3; motif weights deliberately
    # asymmetric in magnitude to exercise reciprocal square-root scaling.
    adjacency = np.zeros((4, 4), dtype=float)
    adjacency[0, 1] = adjacency[1, 0] = 3.0
    adjacency[1, 2] = adjacency[2, 1] = 1.0
    operator = M.motif_diffusion(adjacency, second_order=0.5)
    dense = operator.toarray()
    assert np.allclose(np.diag(dense), 0.0)
    rows = dense.sum(axis=1)
    assert rows[0] > 0 and rows[1] > 0 and rows[2] > 0
    assert np.allclose(rows[:3], 1.0)
    assert np.all(dense[3] == 0.0)
    assert np.all(dense[:, 3] == 0.0)
    # The 2-hop term lets 0 and 2 reach each other; without it they cannot.
    first = M.motif_diffusion(adjacency, second_order=0.0).toarray()
    assert first[0, 2] == 0.0 and dense[0, 2] != 0.0
    assert np.allclose(dense, dense.T) is False  # row normalisation is directional


def test_nonempty_row_mask_requires_a_channel():
    dense = np.array([[0.0, 1.0], [0.0, 0.0]])
    operators = {"a": M.sparse.csr_matrix([[0.0, 1.0], [0.0, 0.0]])}
    assert np.array_equal(M.nonempty_row_mask(operators), np.array([True, False]))
    operators["b"] = M.sparse.csr_matrix(dense * 0)
    assert np.array_equal(M.nonempty_row_mask(operators), np.array([True, False]))
    del dense


def test_empirical_labels_are_cosine_similarities_and_support_filtered():
    anchors = [0, 0, 0, 0, 1, 1, 2]
    targets = [1, 2, 1, 2, 2, 3, 1]
    probabilities, support, kept = M.empirical_next_purchase_distributions(
        anchors, targets, num_items=5, min_support=2
    )
    assert np.array_equal(support[:4], np.array([4, 2, 1, 0]))
    assert np.array_equal(kept, np.array([True, True, False, False, False]))
    first = probabilities.getrow(0).toarray().ravel()
    second = probabilities.getrow(1).toarray().ravel()
    assert np.isclose(np.linalg.norm(first), 1.0)
    assert np.isclose(np.linalg.norm(second), 1.0)
    assert np.isclose(float(first @ second), 0.5)
    pair_i, pair_j = np.array([0]), np.array([1])
    labels = M.build_pair_labels(probabilities, kept, pair_i, pair_j)
    assert np.allclose(labels, np.array([0.5], dtype=np.float32))


def test_unordered_pair_sampling_returns_valid_unique_pairs():
    items = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    left, right = M.sample_unordered_pairs(items, max_pairs=6, seed=5)
    assert len(left) == len(right) == 6
    assert np.all(left < right)
    pairs = set(zip(left.tolist(), right.tolist()))
    assert len(pairs) == 6
    assert all(a in items and b in items for a, b in pairs)
    # All-pairs branch (10 unordered pairs for five items).
    left_all, right_all = M.sample_unordered_pairs(items, max_pairs=100, seed=5)
    assert len(left_all) == 10 and len(set(zip(left_all.tolist(), right_all.tolist()))) == 10


def test_teacher_forward_and_loss_reduce_on_toy_pairs():
    rng = np.random.default_rng(11)
    neighbour_sums = [rng.normal(size=(5, 6)).astype(np.float32) for _ in range(3)]
    labels = np.array([0.2, 0.5, -0.1, 0.8], dtype=np.float32)
    pair_i = np.array([0, 1, 2, 3])
    pair_j = np.array([1, 2, 3, 4])
    torch.manual_seed(11)
    teacher = M.MotifGraphTeacher(6, channel_dim=8, fuse_hidden=16, output_dim=M.COORD_DIM)
    coords = teacher([torch.from_numpy(values) for values in neighbour_sums])
    assert coords.shape == (5, M.COORD_DIM)
    initial = torch.nn.functional.mse_loss(
        torch.nn.functional.cosine_similarity(coords[pair_i], coords[pair_j], dim=-1),
        torch.from_numpy(labels),
    )
    fitted, final_loss = M.train_motif_teacher(
        neighbour_sums, pair_i, pair_j, labels, channel_dim=8, fuse_hidden=16,
        epochs=40, lr=5e-2, weight_decay=0.0, seed=11, device="cpu",
    )
    assert np.isfinite(final_loss)
    assert final_loss < float(initial.detach())
    generated = M.teacher_coordinates(fitted, neighbour_sums)
    valid = np.array([True, True, True, False, True])
    normalised = M.normalise_coordinates(generated, valid)
    assert np.all(normalised[~valid] == 0.0)
    assert np.allclose(np.linalg.norm(normalised[valid], axis=1), 1.0)
