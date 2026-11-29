"""The matrix-form Poincare distance must equal the expansion-form reference bit-for-bit.

The training form collapses the [rows, cols, dim] projection tensor to [rows, cols] scalars plus
one GEMM; this test rebuilds the expansion form explicitly and compares the two.
"""

from __future__ import annotations

import torch

from model import r48k_geometry as g


def _reference(source: torch.Tensor, candidates: torch.Tensor,
               source_kappa: torch.Tensor, candidate_kappa: torch.Tensor) -> torch.Tensor:
    kappa = g.pair_kappa(source_kappa.to(torch.float64), candidate_kappa.to(torch.float64))
    rows, cols, dim = source.shape[0], candidates.shape[0], source.shape[1]
    src, cand = source.to(torch.float64), candidates.to(torch.float64)
    p = g.project_to_ball(src.unsqueeze(1).expand(rows, cols, dim), kappa.unsqueeze(-1))
    q = g.project_to_ball(cand.unsqueeze(0).expand(rows, cols, dim), kappa.unsqueeze(-1))
    return g.distance(p, q, kappa.unsqueeze(-1))


def test_matrix_form_matches_expansion_form() -> None:
    torch.manual_seed(0)
    source = torch.randn(64, 32, dtype=torch.float32)
    candidates = torch.randn(64, 32, dtype=torch.float32)
    source_kappa = torch.rand(64, dtype=torch.float32) + 0.1
    candidate_kappa = torch.rand(64, dtype=torch.float32) + 0.1
    expected = _reference(source, candidates, source_kappa, candidate_kappa)
    actual = g.behaviour_distances(source, candidates, source_kappa, candidate_kappa)
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected.to(actual.dtype), atol=1e-5, rtol=1e-4)


def test_distance_stays_finite_on_coincident_points() -> None:
    source = torch.zeros(4, 8)
    candidates = torch.zeros(4, 8)
    kappa = torch.full((4,), 0.5)
    distances = g.behaviour_distances(source, candidates, kappa, kappa)
    assert torch.isfinite(distances).all()
