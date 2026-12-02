"""Issue #494: the three residual levels bind to one 256-entry codebook table."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(32, 64), codebook_num=3, codebook_dim=16,
                           codebook_size=(256, 256, 256), beta=0.25, dropout=0.0,
                           vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=10)


def test_levels_share_one_parameter():
    model = RQVAE(_cfg(), in_dim=32)
    levels = model.rq.vq_layers
    table = levels[0].embed.weight
    assert all(layer.embed.weight is table for layer in levels)
    # The optimiser sees the shared table once: model.parameters() deduplicates.
    hits = [p for p in model.parameters() if p is table]
    assert len(hits) == 1


def test_init_runs_one_kmeans_and_keeps_per_level_selection():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    z = torch.randn(256, 16)
    model.rq.init_codebook(z, torch.device("cpu"))
    # One KMeans on the first residual: the shared table carries its 256 centres.
    assert model.rq.vq_layers[0].embed.weight.shape == (256, 16)
    out, parts, _, idx = model.rq(z)
    assert idx.shape == (256, 3)
    # Each level still has its own token namespace and residual selection.
    assert idx[:, 0].max() < 256 and idx[:, 1].max() < 256
