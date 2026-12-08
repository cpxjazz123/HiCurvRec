"""Issue #750 GHRQ chunk share: single-card chunk loss weighted by exact item share."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as entry  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _cfg():
    # SK assignment is batch-coupled and cannot be split exactly; the chunk
    # weighting algebra is tested on the frozen hard-assignment path.
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2,
                           codebook_size=(8, 8), codebook_dim=4, dropout=0.0,
                           beta=0.25, vq_type="ghrq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _run(chunks, old=False):
    torch.manual_seed(23)
    model = RQVAE(_cfg(), in_dim=4)
    model.train()
    x = torch.randn(3, 4)
    total = 0.0
    for start, stop in chunks:
        batch = x[start:stop]
        reconstructed, quant_parts, _, _ = model(batch)
        loss, _ = entry.CRITERION(reconstructed, batch, quant_parts)
        share = (loss / len(chunks) if old else
                 entry.chunk_loss_share(loss, batch.shape[0], x.shape[0]))
        share.backward()
        total += float(share.detach())
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return total, grads


def test_chunk_weighting_matches_one_full_batch_for_2_plus_1():
    torch.manual_seed(23)
    full, full_grads = _run([(0, 3)])
    torch.manual_seed(23)
    chunked, chunk_grads = _run([(0, 2), (2, 3)])
    assert abs(full - chunked) <= 1e-6 * max(1.0, abs(full))
    assert set(full_grads) == set(chunk_grads)
    for name in full_grads:
        assert torch.allclose(full_grads[name], chunk_grads[name], atol=2e-6, rtol=1e-5), name


def test_chunk_weighting_matches_one_full_batch_for_1_plus_2():
    torch.manual_seed(23)
    full, full_grads = _run([(0, 3)])
    torch.manual_seed(23)
    chunked, chunk_grads = _run([(0, 1), (1, 3)])
    assert abs(full - chunked) <= 1e-6 * max(1.0, abs(full))
    for name in full_grads:
        assert torch.allclose(full_grads[name], chunk_grads[name], atol=2e-6, rtol=1e-5), name


def test_real_old_rule_deviates_from_the_full_batch():
    torch.manual_seed(23)
    full, full_grads = _run([(0, 3)])
    torch.manual_seed(23)
    old_loss, old_grads = _run([(0, 2), (2, 3)], old=True)
    assert abs(full - old_loss) > 1e-4
    worst = max(float((full_grads[name] - old_grads[name]).abs().max()) for name in full_grads)
    assert worst > 1e-4


def test_old_equal_chunk_mean_has_tail_bias():
    # Scalar version: per-item losses [2, 2, 3] split 2+1. The old equal chunk
    # mean weights the one-item tail as 1/2 of the epoch; the item-share rule
    # weights it as 1/3 and sums to the full-batch mean.
    item_losses = [2.0, 2.0, 3.0]
    old = ((sum(item_losses[:2]) / 2) + item_losses[2]) / 2
    new = (sum(item_losses[:2]) / 2) * (2 / 3) + item_losses[2] * (1 / 3)
    full = sum(item_losses) / 3
    assert abs(old - full) > 1e-6
    assert abs(new - full) < 1e-12
