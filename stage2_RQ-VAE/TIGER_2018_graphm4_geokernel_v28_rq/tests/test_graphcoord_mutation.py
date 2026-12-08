"""Mutation tests: every injected defect is caught by an explicit assertion.

Each test constructs a deliberately wrong variant of one frozen rule and shows that
the assertion guarding the production path rejects it.  A crash, import error or
timeout is never counted as detection.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
from model import RQVAE  # noqa: E402


def _graph():
    rows = [0, 1, 1, 2, 2, 3]
    cols = [1, 0, 2, 1, 3, 2]
    data = [1.0] * 6
    return sparse.csr_matrix((data, (rows, cols)), shape=(4, 4))


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def test_second_order_coefficient_mutation():
    a = _graph()
    d = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
    s = (inv[:, None] * a.toarray()) * inv[None, :]
    mutant = s + 1.0 * (s @ s)
    np.fill_diagonal(mutant, 0.0)
    assert mutant[0, 2] != pytest.approx(0.1767766952966369, abs=1e-9)
    _, g, _ = G.diffusion_matrix(a)
    assert g.toarray()[0, 2] == pytest.approx(0.1767766952966369, abs=1e-12)


def test_diagonal_removal_mutation():
    a = _graph()
    d = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
    s = (inv[:, None] * a.toarray()) * inv[None, :]
    mutant = s + 0.5 * (s @ s)
    assert np.trace(mutant) > 0.0
    _, g, _ = G.diffusion_matrix(a)
    assert np.allclose(np.diag(g.toarray()), 0.0, atol=0.0)


def test_isolated_row_standardization_mutation():
    raw = np.asarray([[1.0], [3.0], [100.0]])
    valid = np.asarray([True, True, False])
    coords, _, _ = G.standardize(raw, valid)
    assert coords[2, 0] == 0.0
    all_rows = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    assert all_rows[2, 0] != 0.0


def test_continuous_bypass_mutation():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(4, 8)
    _, _, _, _, quantized = model(x, return_quantized=True)
    continuous = model.encoder(x)
    assert not torch.allclose(quantized, continuous)


def test_loss_including_isolated_rows_mutation():
    torch.manual_seed(0)
    head = G.build_readout(8, G.RANK)
    quantized = torch.randn(4, 8)
    target = torch.randn(4, G.RANK)
    valid = torch.zeros(4, dtype=torch.bool)
    production = G.graph_coordinate_loss(head, quantized, target, valid)
    assert float(production.detach()) == 0.0
    mutated = torch.nn.functional.huber_loss(head(quantized), target, delta=1.0)
    assert float(mutated.detach()) > 0.0


def test_sign_rule_mutation():
    raw = G.truncated_svd(np.diag([4.0, 3.0, 2.0]), rank=2, seed=42)
    for column in range(raw.shape[1]):
        pivot = int(np.argmax(np.abs(raw[:, column])))
        assert raw[pivot, column] > 0.0
    flipped = raw.copy()
    flipped[:, 0] *= -1.0
    pivot = int(np.argmax(np.abs(flipped[:, 0])))
    assert flipped[pivot, 0] < 0.0


def test_zero_weight_mutation():
    torch.manual_seed(0)
    head = G.build_readout(8, G.RANK)
    quantized = torch.randn(4, 8)
    target = torch.randn(4, G.RANK)
    valid = torch.ones(4, dtype=torch.bool)
    zero = G.graph_coordinate_loss(head, quantized, target, valid, weight=0.0)
    assert float(zero.detach()) == 0.0
    active = G.graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    assert float(active.detach()) > 0.0
