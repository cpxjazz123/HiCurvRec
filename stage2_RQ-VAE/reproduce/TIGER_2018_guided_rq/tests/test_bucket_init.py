"""Issue 598: the first-level codewords follow the attribute buckets at init."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from model.layers import RQLayer  # noqa: E402


def _config():
    return SimpleNamespace(codebook_num=2, codebook_dim=8, codebook_size=16,
                           vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                           fix_code_embs=False, ema_decay=0.99)


def test_bucket_means_initialise_the_first_level():
    torch.manual_seed(0)
    rq = RQLayer(_config())
    x = torch.randn(32, 8)
    buckets = torch.tensor([0] * 16 + [3] * 16)
    rq.init_codebook(x, torch.device("cpu"), buckets)
    w = rq.vq_layers[0].embed.weight
    assert torch.allclose(w[0], x[buckets == 0].mean(0), atol=1e-6)
    assert torch.allclose(w[3], x[buckets == 3].mean(0), atol=1e-6)


def test_finer_level_starts_from_the_fixed_first_codes():
    torch.manual_seed(0)
    cfg = _config()
    cfg.codebook_num = 1
    rq = RQLayer(cfg)
    x = torch.randn(32, 8)
    buckets = torch.tensor([0] * 16 + [3] * 16)
    residual = rq.init_codebook(x, torch.device("cpu"), buckets)
    expected = x - rq.vq_layers[0].embed.weight.data[buckets]
    assert torch.allclose(residual, expected, atol=1e-6)
