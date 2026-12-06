"""Issue #721: R3 reconstruction gradients use exact per-item chunk shares.

Each chunk's reconstruction loss is Eq. (11): a squared L2 sum per item, then an
item mean.  The single-card loop performs one optimizer step per epoch, so the
chunk share must be chunk_items / epoch_items; dividing by n_chunks gives a
short tail a larger per-item weight.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _reconstructed(model, batch):
    quantized, _, _, _ = model.rq(model.encoder(batch))
    return model.decoder(quantized)


def _single(base, batch):
    model = copy.deepcopy(base)
    loss = train_rqvae.reconstruction_loss(_reconstructed(model, batch), batch)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return float(loss.detach()), grads


def _chunks(base, batch, sizes, old_rule=False):
    model = copy.deepcopy(base)
    total = sum(sizes)
    accumulated = None
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        loss = train_rqvae.reconstruction_loss(_reconstructed(model, chunk), chunk)
        if old_rule:
            share = loss / len(sizes)
        else:
            share = train_rqvae.r3_reconstruction_share(loss, chunk.shape[0], total)
        accumulated = share if accumulated is None else accumulated + share
        share.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return float(accumulated.detach()), grads


def _max_diff(left, right):
    assert set(left) == set(right)
    return max(float((left[name] - right[name]).abs().max()) for name in left)


def test_share_formula_and_frozen_tail_ratio():
    assert abs(float(train_rqvae.r3_reconstruction_share(
        torch.tensor(1.0), 2, 3)) - 2 / 3) <= 1e-7
    old_tail = 1.0 / (1700 * 3)
    old_full = 1.0 / (4096 * 3)
    assert abs(old_tail / old_full - 2.4094117647058823) <= 1e-12


def test_unequal_chunks_match_single_batch():
    torch.manual_seed(1)
    base = RQVAE(_cfg(), in_dim=4).eval()
    batch = torch.randn(3, 4)
    expected_loss, expected = _single(base, batch)
    for sizes in ((2, 1), (1, 2)):
        got_loss, got = _chunks(base, batch, sizes)
        assert abs(got_loss - expected_loss) <= 1e-6
        assert _max_diff(got, expected) <= 1e-6


def test_old_equal_chunk_rule_is_biased():
    torch.manual_seed(2)
    base = RQVAE(_cfg(), in_dim=4).eval()
    batch = torch.randn(3, 4)
    expected_loss, expected = _single(base, batch)
    old_loss, old = _chunks(base, batch, (2, 1), old_rule=True)
    assert abs(old_loss - expected_loss) > 1e-3
    assert _max_diff(old, expected) > 1e-6


def test_equal_chunks_match_single_batch():
    torch.manual_seed(3)
    base = RQVAE(_cfg(), in_dim=4).eval()
    batch = torch.randn(4, 4)
    expected_loss, expected = _single(base, batch)
    new_loss, new = _chunks(base, batch, (2, 2))
    old_loss, old = _chunks(base, batch, (2, 2), old_rule=True)
    assert abs(new_loss - expected_loss) <= 1e-6
    assert _max_diff(new, expected) <= 1e-6
    assert abs(old_loss - expected_loss) <= 1e-6
    assert _max_diff(old, expected) <= 1e-6
