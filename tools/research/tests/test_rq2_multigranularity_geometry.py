"""TDD contract tests for the redesigned four-group multigranularity geometry experiment."""
from __future__ import annotations

import numpy as np
import torch

from tools.research.rq2_multigranularity_geometry import (
    CURVATURE,
    DIM,
    GROUP_SPECS,
    RELATION_PAIR_SAMPLES,
    build_supervision_pools,
    geometry_distance_matrix,
    paired_geometry_distance,
    relation_order_loss,
    sample_relation_pairs,
)


def test_four_group_factorial_design_and_shared_model_configuration():
    assert list(GROUP_SPECS) == ["A", "B", "C", "D"]
    expected = {
        "A": ("euclidean", False),
        "B": ("hyperbolic", False),
        "C": ("euclidean", True),
        "D": ("hyperbolic", True),
    }
    for name, (space, relation_supervision) in expected.items():
        spec = GROUP_SPECS[name]
        assert spec["space"] == space
        assert spec["relation_supervision"] is relation_supervision
        assert spec["fuse_normalize"] is True
    assert DIM == 32
    assert CURVATURE == 1.0


def test_paired_geometry_distance_matches_euclidean_norm_and_lorentz_diagonal():
    torch.manual_seed(0)
    left = torch.randn(7, 8, dtype=torch.float64).requires_grad_(True)
    right = torch.randn(7, 8, dtype=torch.float64).requires_grad_(True)

    euclid = paired_geometry_distance(left, right, space="euclidean")
    expected_euclid = torch.linalg.vector_norm(left - right, dim=-1)
    assert torch.allclose(euclid, expected_euclid, atol=1e-12, rtol=0.0)

    from tools.research.rq3_hyperbolic_geometry import lorentz_distance_tangent_matrix

    hyper = paired_geometry_distance(left, right, space="hyperbolic")
    expected_hyper = lorentz_distance_tangent_matrix(
        left, right, curvature=1.0
    ).diagonal()
    assert torch.allclose(hyper, expected_hyper, atol=1e-10, rtol=1e-10)
    assert torch.isfinite(hyper).all()

    (euclid.sum() + hyper.sum()).backward()
    assert torch.isfinite(left.grad).all() and torch.isfinite(right.grad).all()
    assert float(left.grad.abs().sum()) > 0.0
    assert float(right.grad.abs().sum()) > 0.0


def test_geometry_distance_matrix_matches_paired_distances():
    torch.manual_seed(1)
    coords = torch.randn(6, 5, dtype=torch.float64)
    coords = torch.nn.functional.normalize(coords, dim=-1)
    numpy_coords = coords.detach().numpy()
    for space in ("euclidean", "hyperbolic"):
        matrix = geometry_distance_matrix(numpy_coords, space=space, curvature=CURVATURE)
        assert matrix.shape == (6, 6)
        assert np.allclose(matrix, matrix.T, atol=1e-12, rtol=0.0)
        assert np.allclose(np.diag(matrix), 0.0, atol=1e-12, rtol=0.0)
        rows, cols = np.triu_indices(6, k=1)
        left = torch.from_numpy(numpy_coords[rows]).to(torch.float64)
        right = torch.from_numpy(numpy_coords[cols]).to(torch.float64)
        paired = paired_geometry_distance(
            left, right, space=space, curvature=CURVATURE
        ).numpy()
        assert np.allclose(matrix[rows, cols], paired, atol=1e-10, rtol=1e-10)


def _nested_synthetic_labels(num_items: int = 128) -> np.ndarray:
    items = np.arange(num_items, dtype=np.int64)
    # Six coarsest-to-finest nested partitions; finest has pairs for all levels.
    return np.stack(
        [items // (2 ** (6 - level)) for level in range(6)]
    ).astype(np.int32)


def test_supervision_pools_satisfy_exact_relation_definitions_and_sampling_is_deterministic():
    labels = _nested_synthetic_labels()
    pools = build_supervision_pools(labels, pool_size=64, seed=7)
    assert sorted(pools) == [1, 2, 3, 4, 5]
    for level in range(1, 6):
        coarse = labels[level - 1]
        fine = labels[level]
        for name in ("fine", "coarse", "inter"):
            pi, pj = pools[level][name]
            assert pi.shape == pj.shape and pi.size > 0
            assert pi.min() >= 0 and pj.min() >= 0
            assert pi.max() < len(labels[0]) and pj.max() < len(labels[0])
            assert np.all(pi != pj)
        pi, pj = pools[level]["fine"]
        assert np.all(fine[pi] == fine[pj])
        pi, pj = pools[level]["coarse"]
        assert np.all(coarse[pi] == coarse[pj])
        assert np.all(fine[pi] != fine[pj])
        pi, pj = pools[level]["inter"]
        assert np.all(coarse[pi] != coarse[pj])

    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    rng_c = np.random.default_rng(124)
    batch_a = sample_relation_pairs(pools, rng_a, per_class=min(16, 64))
    batch_b = sample_relation_pairs(pools, rng_b, per_class=min(16, 64))
    batch_c = sample_relation_pairs(pools, rng_c, per_class=min(16, 64))
    assert sorted(batch_a) == [1, 2, 3, 4, 5]
    for level in range(1, 6):
        for name in ("fine", "coarse", "inter"):
            assert np.array_equal(batch_a[level][name][0], batch_b[level][name][0])
            assert np.array_equal(batch_a[level][name][1], batch_b[level][name][1])
        # Different seed should change at least one sampled pair at some level.
    any_changed = any(
        not np.array_equal(batch_a[level][name][0], batch_c[level][name][0])
        for level in range(1, 6)
        for name in ("fine", "coarse", "inter")
    )
    assert any_changed
    assert RELATION_PAIR_SAMPLES > 0


def test_relation_order_loss_prefers_fine_lt_coarse_lt_inter_and_backpropagates():
    # Four coarse groups of four; each coarse group has two fine pairs.
    coords = torch.tensor(
        [
            [0.0, 0.0], [0.1, 0.0],    # fine pair 0 (distance 0.1)
            [0.8, 0.0], [1.2, 0.0],    # coarse pair 0 within coarse group 0
            [3.0, 0.0], [4.0, 0.0],    # inter pair 0
            [0.0, 3.0], [0.1, 3.0],
            [0.8, 3.0], [1.2, 3.0],
            [3.0, 3.0], [4.0, 3.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    fine = (np.array([0, 6]), np.array([1, 7]))
    coarse = (np.array([2, 8]), np.array([3, 9]))
    inter = (np.array([4, 10]), np.array([5, 11]))
    ordered = {1: {"fine": fine, "coarse": coarse, "inter": inter}}
    reversed_distances = {
        1: {"fine": inter, "coarse": coarse, "inter": fine}
    }
    loss_ordered = relation_order_loss(coords, ordered, space="euclidean")
    loss_reversed = relation_order_loss(
        coords, reversed_distances, space="euclidean"
    )
    assert loss_ordered.ndim == 0 and loss_ordered < loss_reversed
    loss_ordered.backward()
    assert torch.isfinite(coords.grad).all()
    assert float(coords.grad.abs().sum()) > 0.0

    coords_h = coords.detach().clone().requires_grad_(True)
    loss_h = relation_order_loss(
        coords_h, ordered, space="hyperbolic", curvature=CURVATURE
    )
    assert loss_h.ndim == 0 and torch.isfinite(loss_h)
    loss_h.backward()
    assert torch.isfinite(coords_h.grad).all()
    assert float(coords_h.grad.abs().sum()) > 0.0
