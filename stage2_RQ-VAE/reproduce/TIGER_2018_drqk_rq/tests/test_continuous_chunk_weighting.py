"""Issue #709: unequal final chunks must keep per-item Eq. (2) weights.

Each chunk returns the mean over its own items.  The one optimizer update per
epoch must weight that chunk mean by chunk_items / epoch_items; dividing by the
number of chunks gives tail items a larger coefficient.  For 2+1 chunks the old
weights are 1/4, 1/4, 1/2 instead of 1/3 each.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def _grads(model, batch, sizes, use_old_rule):
    chunks = []
    start = 0
    for size in sizes:
        chunks.append(batch[start:start + size])
        start += size
    total = sum(sizes)
    accumulated = None
    for chunk in chunks:
        loss = train_rqvae.continuous_reconstruction_loss(
            drqk.continuous_reconstruction(model, chunk), chunk)
        scaled = (loss / len(chunks) if use_old_rule
                  else train_rqvae.continuous_chunk_loss(loss, chunk.shape[0], total))
        accumulated = scaled if accumulated is None else accumulated + scaled
        scaled.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return float(accumulated.detach()), grads


def _single(base, batch):
    model = copy.deepcopy(base)
    loss = train_rqvae.continuous_reconstruction_loss(
        drqk.continuous_reconstruction(model, batch), batch)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return float(loss.detach()), grads


def _max_diff(left, right):
    assert set(left) == set(right)
    return max(float((left[name] - right[name]).abs().max()) for name in left)


def test_chunk_weight_formula():
    assert abs(train_rqvae.continuous_chunk_loss(torch.tensor(2.0), 2, 3).item() - 4.0 / 3) <= 1e-7
    assert abs(train_rqvae.continuous_chunk_loss(torch.tensor(2.0), 1, 3).item() - 2.0 / 3) <= 1e-7
    # The frozen 9,892-item split has 4096/4096/1700 chunks.  The old rule
    # gives a 1700-item tail item 2.4094x the coefficient of a full-block item.
    old_tail = 1.0 / (1700 * 3)
    old_full = 1.0 / (4096 * 3)
    assert abs(old_tail / old_full - 2.4094117647058823) <= 1e-12


def test_two_plus_one_chunks_match_single_batch():
    torch.manual_seed(5)
    base = RQVAE(_cfg(), in_dim=8).eval()
    batch = torch.randn(3, 8)
    expected_loss, expected = _single(base, batch)
    for sizes in ((2, 1), (1, 2)):
        model = copy.deepcopy(base)
        got_loss, got = _grads(model, batch, sizes, use_old_rule=False)
        assert abs(got_loss - expected_loss) <= 1e-6
        assert _max_diff(got, expected) <= 1e-6


def test_old_equal_chunk_rule_is_biased_by_chunk_length():
    torch.manual_seed(6)
    base = RQVAE(_cfg(), in_dim=8).eval()
    batch = torch.randn(3, 8)
    expected_loss, expected = _single(base, batch)
    model = copy.deepcopy(base)
    old_loss, old = _grads(model, batch, (2, 1), use_old_rule=True)
    assert abs(old_loss - expected_loss) > 1e-3
    assert _max_diff(old, expected) > 1e-6


def test_equal_two_plus_two_unchanged():
    torch.manual_seed(7)
    base = RQVAE(_cfg(), in_dim=8).eval()
    batch = torch.randn(4, 8)
    expected_loss, expected = _single(base, batch)
    model = copy.deepcopy(base)
    got_loss, got = _grads(model, batch, (2, 2), use_old_rule=False)
    assert abs(got_loss - expected_loss) <= 1e-6
    assert _max_diff(got, expected) <= 1e-6
    old_model = copy.deepcopy(base)
    old_loss, old = _grads(old_model, batch, (2, 2), use_old_rule=True)
    assert abs(old_loss - expected_loss) <= 1e-6
    assert _max_diff(old, expected) <= 1e-6
