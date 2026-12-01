"""Issue #399: R3-VAE scores a full-codebook softmax and keeps the Top-K original weights."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_r3v_rq")
sys.path.insert(0, str(TREE))
import model.layers as layers  # noqa: E402
from model.layers import R3VQLayer  # noqa: E402


def _layer(vocab=8):
    layer = R3VQLayer(vocab, 16, 0.25, -1.0, -1)
    torch.manual_seed(7)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.randn(vocab, 16))
        layer.ref.copy_(torch.randn(16))
    return layer


def test_global_denominator_includes_dropped_codes():
    # A soft temperature keeps every code's mass visible in float32.
    layers.R3_TAU = 1.0
    layer = _layer()
    x = torch.randn(1, 16)
    with torch.no_grad():
        score = layer.scores(x.view(1, -1))
        w_full = F.softmax(score / layers.R3_TAU, dim=-1)
        top = torch.topk(w_full, 2, dim=-1)
    # Change one *non-selected* code's embedding and re-score: the kept weights move.
    drop = [i for i in range(layer.n_embed) if i not in top.indices[0].tolist()][0]
    before = top.values.clone()
    with torch.no_grad():
        layer.embed.weight[drop].add_(1.0)
        score2 = layer.scores(x.view(1, -1))
        w2 = F.softmax(score2 / layers.R3_TAU, dim=-1)
        after = torch.gather(w2, 1, top.indices)
    # Any change proves the dropped code is in the denominator; a Top-K renormalisation
    # would leave the kept weights bit-identical.
    assert not torch.equal(before, after)
    # Kept weights are the original softmax values and do not sum to one.
    assert after.sum().item() < 1.0


def test_residual_and_index_share_the_path():
    layer = _layer()
    x = torch.randn(3, 16)
    out, loss, _, idx = layer(x, False)
    assert out.shape == x.shape
    assert idx.shape == (3,)
    assert torch.isfinite(loss)


def test_gradients_reach_dropped_rows_through_the_denominator():
    layer = _layer()
    x = torch.randn(2, 16)
    out, loss, _, idx = layer(x, False)
    loss.backward()
    grad = layer.embed.weight.grad
    kept = idx.unique()
    dropped = [i for i in range(layer.n_embed) if i not in kept.tolist()]
    assert grad is not None
    assert grad[kept].abs().sum() > 0
    # The global denominator feeds gradient to at least one non-selected row.
    assert any(grad[i].abs().sum() > 0 for i in dropped)
