"""Issue #354 group 6 tests (DRQ): residual k-means refit shrinks residuals and reproduces codes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_drqk_rq")
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


class Toy(torch.nn.Module):
    class RQ(torch.nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.vq_layers = torch.nn.ModuleList(layers)
    def __init__(self, layers):
        super().__init__()
        self.encoder = torch.nn.Identity()
        self.rq = Toy.RQ(layers)


def test_residual_kmeans_shrinks_and_reproduces():
    model = RQVAE(_cfg(), in_dim=32).eval()
    emb = torch.randn(400, 32)
    with torch.no_grad():
        z = model.encoder(emb)
    report = drqk.residual_kmeans_refit(model, emb)
    norms = [r["residual_norm_mean"] for r in report["levels"]]
    assert norms[0] >= norms[1] >= norms[2]
    # the saved codebooks reproduce the same index path the export would take
    _, _, _, codes = model.rq(z)
    r = z
    manual = []
    for l, layer in enumerate(model.rq.vq_layers):
        i = torch.argmin(layer._distances(r), dim=-1)
        manual.append(i)
        r = r - layer.embed.weight[i]
    for l in range(3):
        assert torch.equal(codes[:, l], manual[l])
