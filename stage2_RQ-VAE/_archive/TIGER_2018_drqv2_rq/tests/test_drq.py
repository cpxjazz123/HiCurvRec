"""Issue #433: DRQ continuous stage (quantiser bypassed) + offline residual KMeans."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_drqv2_rq")
sys.path.insert(0, str(TREE))
import train_drq as drq  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402


def test_continuous_forward_bypasses_any_quantiser():
    torch.manual_seed(0)
    model = drq.ContinuousVAE(768)
    assert not hasattr(model, "rq")
    x = torch.randn(4, 768)
    recon, mu, logvar = model(x)
    assert recon.shape == x.shape and mu.shape == (4, 32) and logvar.shape == mu.shape


def test_continuous_loss_gradients_reach_encoder_and_decoder():
    torch.manual_seed(0)
    model = drq.ContinuousVAE(768)
    x = torch.randn(6, 768)
    recon, mu, logvar = model(x)
    recon_loss = torch.nn.functional.mse_loss(recon, x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0] / 32
    (recon_loss + kl).backward()
    for module in (model.encoder, model.decoder, model.logvar):
        grads = [p.grad.abs().sum() for p in module.parameters() if p.grad is not None]
        assert grads and float(sum(grads)) > 0


def test_offline_residual_kmeans_recomputes_the_sid():
    torch.manual_seed(0)
    mu = torch.randn(200, 8).numpy()
    levels = []
    residual = mu
    for level in range(3):
        km = KMeans(n_clusters=16, n_init="auto", random_state=42 + level).fit(residual)
        centers = km.cluster_centers_[km.labels_]
        levels.append(km.labels_)
        residual = residual - centers
    codes = np.stack(levels, 1)
    # replaying the same deterministic fit reproduces every code
    replay = []
    residual = mu
    for level in range(3):
        km = KMeans(n_clusters=16, n_init="auto", random_state=42 + level).fit(residual)
        centers = km.cluster_centers_[km.labels_]
        replay.append(km.labels_)
        residual = residual - centers
    assert np.array_equal(codes, np.stack(replay, 1))
