"""Regression test: the Stage3 quality gate reads RQ-OPQ's 3-code SID.

The generic level walker only sees the coarse RQ table.  Without the explicit
OPQ descriptor the gate refuses a perfectly valid 3-code SID with "1 codebook
levels cannot encode a 3-code SID".  This test compares the measurement against
the candidate's own ``OPQ2Layer._code_level`` hard reconstruction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))

from model.opq import OPQ2Layer  # noqa: E402
from tools.research.stage2.sid_quality import measure_vectors  # noqa: E402


def _orthogonal(dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=generator))
    return q


def test_measure_vectors_matches_opq_hard_reconstruction():
    dim, sub_dim, size, rows = 8, 4, 5, 7
    torch.manual_seed(0)
    rotation = _orthogonal(dim, 11)
    center = torch.randn(dim)
    coarse = torch.randn(size, dim)
    sub_tables = [torch.randn(size, sub_dim), torch.randn(size, sub_dim)]

    module = OPQ2Layer(codebook_size=size, dim=dim, subspaces=2)
    with torch.no_grad():
        module.R.copy_(rotation)
        module.center.copy_(center)
        module.codebooks[0].weight.copy_(sub_tables[0])
        module.codebooks[1].weight.copy_(sub_tables[1])

    z = torch.randn(rows, dim)
    tokens = torch.randint(0, size, (rows, 3))
    layers = [(torch.eye(dim), torch.zeros(dim))]
    q0 = coarse[tokens[:, 0]]
    residual = z - q0
    hard, _, indices = module._code_level(residual)
    tokens = torch.cat([tokens[:, :1], torch.stack(indices, dim=-1).detach()], dim=1)
    error, effective_rank = measure_vectors(
        z.numpy(), layers, [coarse], tokens.numpy(),
        opq={"R": rotation, "center": center, "subs": sub_tables},
    )

    expected = float(torch.linalg.vector_norm(z - (q0 + hard), dim=1).mean().detach())
    assert abs(error - expected) < 1e-6
    assert np.isfinite(effective_rank) and effective_rank > 0
