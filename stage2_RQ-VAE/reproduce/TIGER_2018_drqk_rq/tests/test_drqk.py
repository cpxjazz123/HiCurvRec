"""Issue #354 group 6 tests (DRQ): residual k-means refit shrinks residuals and reproduces codes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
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


def test_continuous_stage_bypasses_the_quantizer():
    """Issue #659: stage 1 is decoder(encoder(x)); the RQ stack gets no gradient."""
    model = RQVAE(_cfg(), in_dim=32).eval()
    batch = torch.randn(16, 32)
    got = drqk.continuous_reconstruction(model, batch)
    expected = model.decoder(model.encoder(batch))
    assert torch.allclose(got, expected, atol=1e-6)
    loss = (got - batch).pow(2).mean()
    loss.backward()
    rq_grads = [p.grad for layer in model.rq.vq_layers for p in layer.parameters()]
    assert all(g is None or float(g.abs().sum()) == 0.0 for g in rq_grads)
    enc = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
              if p.grad is not None)
    dec = sum(float(p.grad.abs().sum()) for p in model.decoder.parameters()
              if p.grad is not None)
    assert enc > 0.0 and dec > 0.0


def test_overlap_rate_matches_eq1_and_inverts_to_keff():
    """Issue #659: O_pi and K_eff = 1/O_pi follow paper Eq. (1)."""
    torch.manual_seed(0)
    codebook = torch.randn(8, 4)
    prior = torch.softmax(torch.randn(8), dim=0)
    sigma2 = 0.5
    got = drqk.overlap_rate(codebook, prior, sigma2)
    dist2 = (codebook[:, None, :] - codebook[None, :, :]).pow(2).sum(-1)
    ref = (prior[:, None] * prior[None, :]
           * torch.exp(-dist2 / (4.0 * sigma2))).sum()
    assert torch.allclose(got, ref.double(), atol=1e-8)
    assert torch.allclose(drqk.effective_codebook_size(codebook, prior, sigma2),
                          1.0 / got, atol=1e-8)
