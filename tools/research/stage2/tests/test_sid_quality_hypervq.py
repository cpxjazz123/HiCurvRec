"""Regression test: the Stage3 quality gate reads HyperVQ's Eq. 9 code vectors."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from tools.research.stage2.sid_quality import _hypervq_tables, measure_vectors  # noqa: E402


def test_hypervq_tables_are_eq9_and_measure_vectors_uses_them():
    dim, size, rows = 4, 3, 5
    torch.manual_seed(31)
    state = {}
    units = []
    for level in range(3):
        a = torch.randn(size, dim)
        r = torch.randn(size) * 0.3
        state[f"rq.vq_layers.{level}.a"] = a
        state[f"rq.vq_layers.{level}.r"] = r
        units.append(r.unsqueeze(-1) * a / a.norm(dim=-1, keepdim=True))
    tables = _hypervq_tables(state)
    assert len(tables) == 3
    for got, want in zip(tables, units):
        assert torch.allclose(got, want, atol=1e-6)

    embeddings = torch.randn(rows, dim)
    tokens = torch.randint(0, size, (rows, 3))
    error, effective_rank = measure_vectors(
        embeddings.numpy(), [(torch.eye(dim), torch.zeros(dim))], tables, tokens.numpy())
    coarse = tables[0][tokens[:, 0]]
    residual = embeddings - coarse
    quantised = coarse + tables[1][tokens[:, 1]] + tables[2][tokens[:, 2]]
    expected = float(torch.linalg.vector_norm(embeddings - quantised, dim=1).mean())
    assert abs(error - expected) < 1e-6
    assert np.isfinite(effective_rank) and effective_rank > 0
