"""Issue #713: the endpoint helper must move CPU catalog embeddings to model device.

The frozen single-GPU entry receives CPU embeddings while the model is on
CUDA.  residual_kmeans_refit moves them internally, but export must use the
same moved tensor.  Reference tokens are computed independently with direct
squared differences and hard centroid residuals.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def _reference_tokens(model, embeddings):
    latent = model.encoder(embeddings)
    residual = latent
    tokens = []
    for layer in model.rq.vq_layers:
        centers = layer.get_code_embs().detach()
        dist = (residual[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
        idx = torch.argmin(dist, dim=-1)
        tokens.append(idx)
        residual = residual - centers[idx]
    return torch.stack(tokens, dim=-1)


def _run(tmp_path, device):
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=8).to(device).eval()
    embeddings = torch.randn(24, 8)  # deliberately CPU
    ckpt = tmp_path / "rqvae_best.pth"
    sid_path = tmp_path / "sids_for_hgrec.npy"
    json_path = tmp_path / "item_sids.json"
    raw, sid, _ = train_rqvae.save_final_checkpoint_and_export(
        model, embeddings, ckpt, sid_path, json_path, [4, 4, 4],
        final_collision=0.25, epoch=7, seed=42)

    moved = embeddings.to(device)
    reference = _reference_tokens(model, moved).cpu().numpy()
    assert np.array_equal(raw, reference)
    assert np.array_equal(sid[:, :3], raw)
    assert np.array_equal(np.load(sid_path), sid)

    loaded = RQVAE(_cfg(), in_dim=8).to(device).eval()
    loaded.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    reloaded = loaded.get_indices(moved).cpu().numpy()
    assert np.array_equal(reloaded, raw)
    for level in range(3):
        assert torch.equal(
            loaded.rq.vq_layers[level].get_code_embs(),
            model.rq.vq_layers[level].get_code_embs())


def test_endpoint_moves_cpu_embeddings_to_cuda(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the frozen single-GPU endpoint")
    _run(tmp_path, torch.device("cuda:0"))


def test_endpoint_cpu_fallback(tmp_path):
    _run(tmp_path, torch.device("cpu"))
