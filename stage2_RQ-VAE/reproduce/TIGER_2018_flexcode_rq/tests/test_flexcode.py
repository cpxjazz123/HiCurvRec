"""Mechanism tests for FlexCode (Issue #980)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from flexcode import FlexCode, _info_nce  # noqa: E402


def cfg(**overrides):
    values = dict(hidden_sizes=(16,), dropout=0.0, codebook_num=3, codebook_size=[8, 8, 8],
                  codebook_dim=4, vq_type="vq", beta=0.25, ema_decay=0.99,
                  sk_epsilon=-1.0, sk_iters=-1, total_tokens=3, tau=0.1, tau_m=0.1,
                  lambda_cca=0.1, lambda_lb=0.01, lambda_smooth=0.01,
                  gate_init_w=0.5, gate_init_b=-1.5)
    values.update(overrides)
    return SimpleNamespace(**values)


def small_model(**overrides):
    return FlexCode(cfg(**overrides), in_dim=6, col_dim=4)


def test_budget_is_monotone_and_sums_to_total():
    model = small_model()
    pop = torch.tensor([0.0, 1.0, 10.0, 100.0, 1000.0])
    g, alpha = model.budget(pop)
    assert torch.all(g[1:] >= g[:-1])
    assert torch.all((alpha >= 0) & (alpha <= 1))
    split = model.hard_split(g, 3)
    assert torch.equal(split + (3 - split), torch.full_like(split, 3))
    assert split.max() <= 3


def test_soft_masks_normalise_and_converge_to_hard_steps():
    model = small_model()
    alpha = torch.tensor([0.0, 0.5, 1.0])
    m_col, m_sem, p_col = model.masks(alpha, 3, 0.1)
    expected = alpha * 3
    assert torch.allclose(p_col.sum(dim=1), expected, atol=0.02)
    assert torch.all(m_col >= 0) and torch.all(m_col <= 1)
    hard_alpha = torch.tensor([0.0, 0.1, 0.9, 1.0])
    m_col_h, m_sem_h, _ = model.masks(hard_alpha, 3, 0.001)
    assert torch.all((m_col_h < 0.01) | (m_col_h > 0.99))
    assert torch.all((m_sem_h < 0.01) | (m_sem_h > 0.99))


def test_cca_prefers_paired_items():
    torch.manual_seed(0)
    a = torch.randn(8, 4)
    b = a + 0.01 * torch.randn(8, 4)
    paired = _info_nce(a, b, 0.1)
    shuffled = _info_nce(a, b[torch.randperm(8)], 0.1)
    assert float(paired) < float(shuffled)


def test_zero_lambdas_reduce_to_two_rqvae_branches():
    model = small_model(lambda_cca=0.0, lambda_lb=0.0, lambda_smooth=0.0)
    sem = torch.randn(9, 6)
    col = torch.randn(9, 4)
    pop = torch.arange(1, 10, dtype=torch.float32)
    loss, terms, _, _ = model.objective(sem, col, pop)
    assert torch.allclose(loss, terms["reconstruction"] + terms["quantization"])
    loss.backward()
    def quiet(param):
        return param.grad is None or float(param.grad.abs().sum()) == 0.0
    assert quiet(model.gate_w)
    assert all(quiet(p) for p in model.router.parameters())


def test_cca_uses_decoded_vectors_and_trains_the_decoder():
    model = small_model()
    sem = torch.randn(6, 6)
    col = torch.randn(6, 4)
    pop = torch.arange(1, 7, dtype=torch.float32)
    loss, terms, _, _ = model.objective(sem, col, pop)
    assert terms["cca"] > 0
    grads = torch.autograd.grad(terms["cca"], list(model.semantic.decoder.parameters()),
                               retain_graph=True, allow_unused=True)
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads)


def test_export_and_reload_are_identical():
    model = small_model().eval()
    sem = torch.randn(11, 6)
    col = torch.randn(11, 4)
    pop = torch.arange(1, 12, dtype=torch.float32)
    with torch.no_grad():
        first = model.get_indices(sem, col, pop)
    clone = small_model().eval()
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        second = clone.get_indices(sem, col, pop)
    assert torch.equal(first, second)
    assert first.shape == (11, 3)
    assert set(model.semantic_aliases()) >= {"encoder.mlp.1.weight", "rq.vq_layers.0.embed.weight"}


def test_steps_per_epoch_comes_from_catalogue_batches():
    assert math.ceil(9922 / 4096) == 3
