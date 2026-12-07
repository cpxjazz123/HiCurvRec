"""Issue #354 group 5: Guided SID - the first-level hard index comes from a fixed bucket map."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(256, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_bucket_map_coverage_and_range():
    p = TREE.parents[2] / "results/research/issue354/guided_sid_buckets.npz"
    buckets = np.load(p)["buckets"]
    assert buckets.shape == (9922,)
    assert buckets.min() == 0 and buckets.max() < 256
    assert len(np.unique(buckets)) > 50
    # The unknown group keeps the reserved id 0.
    assert (buckets == 0).sum() > 0


def test_forced_first_code_is_used_and_trains_the_codebook():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(16, 64)
    first = torch.randint(0, 256, (16,))
    z = model.encoder(x)
    q, parts, _, tokens = model.rq(z, first_codes=first)
    assert torch.equal(tokens[:, 0], first)
    from losses.quantization import quantization_total
    loss = torch.nn.functional.mse_loss(q, z) + quantization_total(parts, 0.25)
    loss.backward()
    grad = model.rq.vq_layers[0].embed.weight.grad
    selected = first.unique()
    assert grad is not None and grad[selected].abs().sum() > 0
    # The finer levels still select by residual geometry.
    assert tokens[:, 1].unique().numel() > 1


def test_export_indices_match_the_forced_codes():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(8, 64)
    first = torch.randint(0, 256, (8,))
    with torch.no_grad():
        tokens = model.get_indices(x, first_codes=first)
    assert torch.equal(tokens[:, 0], first)


def test_forced_first_code_receives_the_reconstruction_gradient():
    """Issue 481: the forced first layer feeds its code vector without the STE."""
    torch.manual_seed(1)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(16, 64)
    first = torch.randint(0, 256, (16,))
    z = model.encoder(x)
    q, parts, _, tokens = model.rq(z, first_codes=first)
    # Reconstruction only: no commitment and no codebook term.
    loss = torch.nn.functional.mse_loss(q, z)
    loss.backward()
    grad = model.rq.vq_layers[0].embed.weight.grad
    selected = first.unique()
    assert grad is not None and grad[selected].abs().sum() > 0, (
        "the reconstruction gradient does not reach the forced first-layer code vector")
