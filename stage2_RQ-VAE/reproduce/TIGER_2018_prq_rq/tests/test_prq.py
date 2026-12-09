"""PRQ-KMeans mechanism tests (Issue #977)."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))
import prq  # noqa: E402
from model.model import RQVAE  # noqa: E402


def test_projection_residual_is_orthogonal_and_closed_form():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(20, 5))
    c = rng.normal(size=(20, 5))
    v = prq.projection_residual(r, c)
    assert np.abs(np.sum(v * prq._normalise(c), axis=1)).max() < 1e-6
    coeff = np.sum(r * c, axis=1, keepdims=True) / np.sum(c * c, axis=1, keepdims=True)
    closed = prq._normalise(r - coeff * c)
    assert np.allclose(v, closed, atol=1e-10)


def test_projection_is_minimum_change_orthogonal():
    rng = np.random.default_rng(1)
    r, c = rng.normal(size=5), rng.normal(size=5)
    v = prq.projection_residual(r[None, :], c[None, :])[0]
    # Any orthogonal vector w has ||w-r|| >= ||v-r||.
    basis = np.linalg.svd(c[None, :])[2][1:]
    for _ in range(20):
        w = basis.T @ rng.normal(size=basis.shape[0])
        assert np.linalg.norm(w - r) >= np.linalg.norm(v - r) - 1e-10


def test_global_removal_removes_the_mean_and_changes_codes():
    rng = np.random.default_rng(2)
    directions = np.stack([np.eye(4)[i] * 0.3 for i in range(4)])
    x = np.concatenate([8.0 + directions, 8.0 - directions] * 10)
    xbar = prq._normalise(x)
    mu = xbar.mean(axis=0)
    removed = prq.global_remove(xbar, mu)
    assert np.abs(removed @ mu).max() < 1e-10
    state = prq.fit_prq(x, (2,), topk=2, beta=15, iterations=5, seed=0)
    codes_with, _, _ = prq.encode_prq(x, state)
    state_no = dict(state); state_no["mu"] = np.zeros_like(state["mu"])
    codes_without, _, _ = prq.encode_prq(x, state_no)
    assert not np.array_equal(codes_with, codes_without)


def test_topk_weights_are_normalised_and_k1_is_hard():
    scores = np.array([[0.9, 0.8, 0.1], [0.2, 0.7, 0.3]])
    w = prq.soft_topk_weights(scores, topk=2, beta=15)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert w[0, 2] == 0 and w[1, 0] == 0
    hard = prq.soft_topk_weights(scores, topk=1, beta=15)
    assert hard[0, 0] == 1 and hard[1, 1] == 1
    assert np.count_nonzero(hard) == 2


def test_recursion_produces_unit_residuals_and_tokens():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 4))
    state = prq.fit_prq(x, (8, 8, 8), topk=2, beta=15, iterations=3, seed=0)
    tokens, residuals, final = prq.encode_prq(x, state)
    assert tokens.shape == (30, 3)
    assert final.shape == (30, 4)
    for residual in residuals:
        assert np.allclose(np.linalg.norm(residual, axis=1), 1.0, atol=1e-6)
    diag = prq.diagnostics(tokens, state["codebooks"], residuals)
    assert len(diag["active_codes"]) == 3
    assert diag["collision"] == pytest.approx(1 - len(np.unique(tokens, axis=0)) / 30)


def test_export_state_reload_is_identical(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(50, 4)).astype(np.float32)
    state = prq.fit_prq(x, (8, 8, 8), topk=2, beta=15, iterations=3, seed=0)
    tokens, _, _ = prq.encode_prq(x, state)
    cfg = SimpleNamespace(codebook_num=3, codebook_size=(8, 8, 8), codebook_dim=4)
    model = RQVAE(cfg, in_dim=4)
    model.mu.copy_(torch.from_numpy(state["mu"]))
    model.codebooks.copy_(torch.from_numpy(np.stack(state["codebooks"])))
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": model.state_dict()}, path)
    restored = RQVAE(cfg, in_dim=4)
    restored.load_state_dict(torch.load(path)["state_dict"])
    again = restored.get_indices(torch.from_numpy(x)).numpy()
    assert np.array_equal(tokens, again)
    assert not hasattr(restored, "decoder")
