import math

import numpy as np
import torch

from tools.research.prediction_geometry import experiment2 as E


def test_lorentz_tangent_origin_and_collinear_distance():
    raw = torch.zeros((2, 3), dtype=torch.float64)
    raw[1, 0] = 0.7
    points = E.exp0_tangent(raw)
    assert torch.allclose(points[0], torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(
        points[1],
        torch.tensor(
            [math.cosh(0.7), math.sinh(0.7), 0.0, 0.0], dtype=torch.float64
        ),
    )
    matrix = E.pairwise_distance_matrix(raw, "Hyperbolic")
    # Geodesic on the hyperboloid along a single direction is additive.
    assert abs(float(matrix[0, 1]) - 0.7) < 1e-5
    assert abs(float(matrix[1, 1])) < 1e-6
    assert torch.allclose(matrix, matrix.T, atol=1e-6)


def test_euclidean_pairwise_matches_manual_distance():
    raw = torch.tensor([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]], dtype=torch.float32)
    matrix = E.pairwise_distance_matrix(raw, "Euclidean")
    assert abs(float(matrix[0, 1]) - 5.0) < 1e-4
    assert abs(float(matrix[0, 2]) - 1.0) < 1e-4
    assert abs(float(matrix[1, 2]) - math.sqrt(20.0)) < 1e-4
    idx_i = torch.tensor([0, 1], dtype=torch.long)
    idx_j = torch.tensor([1, 2], dtype=torch.long)
    pair = E.pair_distances_from_params(raw, "Euclidean", idx_i, idx_j)
    assert torch.allclose(pair, matrix[idx_i, idx_j], atol=1e-5)


def test_band_definition_and_relative_rmse():
    target = np.linspace(0.5, 1.0, 9)
    lower, upper = E.band_thresholds(target)
    masks = E.band_names(target, lower, upper)
    assert set(masks) == {"fine", "medium", "coarse"}
    assert (masks["fine"] | masks["medium"] | masks["coarse"]).all()
    assert not (masks["fine"] & masks["medium"]).any()
    assert not (masks["medium"] & masks["coarse"]).any()
    assert E.relative_rmse(target, target) == 0.0
    assert abs(E.relative_rmse(target + 0.1, target) - 0.1 / np.sqrt(np.mean(target**2))) < 1e-12
    table = E.distortion_by_band(target + 0.1, target, lower, upper)
    assert table["overall"]["n_pairs"] == len(target)
    assert table["fine"]["n_pairs"] + table["medium"]["n_pairs"] + table["coarse"]["n_pairs"] == len(target)
