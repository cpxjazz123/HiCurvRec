"""Issue #707: the DRQ endpoint checkpoint and exported SID share one fitted codebook.

The old entry captured ``state_dict`` before ``residual_kmeans_refit`` replaced the
codebooks, then exported from the updated in-memory model.  The new endpoint helper
must save the post-fit codebooks, and a fresh reload plus an independent recursive
KMeans reference must reproduce the exported indices.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def _reference_fit(model, embeddings, seed=42):
    reference = copy.deepcopy(model)
    residual = reference.encoder(embeddings).detach()
    for level, layer in enumerate(reference.rq.vq_layers):
        centers = KMeans(n_clusters=layer.n_embed, n_init=1,
                         random_state=seed + level, max_iter=300
                         ).fit(residual.detach().cpu().numpy()).cluster_centers_
        centers = torch.tensor(centers, dtype=residual.dtype)
        layer.embed.weight.data.copy_(centers)
        indices = torch.argmin(layer._distances(residual), dim=-1)
        residual = residual - layer.embed.weight[indices]
    with torch.no_grad():
        tokens = reference.get_indices(embeddings).cpu().numpy().astype(np.int64)
    return reference, tokens


def test_endpoint_checkpoint_contains_the_fitted_codebooks(tmp_path):
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=8).eval()
    before = copy.deepcopy(model)
    embeddings = torch.randn(32, 8)
    checkpoint = tmp_path / "rqvae_best.pth"
    sid_path = tmp_path / "sids_for_hgrec.npy"
    json_path = tmp_path / "item_sids.json"

    raw_tokens, sid, report = train_rqvae.save_final_checkpoint_and_export(
        model, embeddings, checkpoint, sid_path, json_path,
        [4, 4, 4], final_collision=0.25, epoch=7, seed=42)

    payload = torch.load(checkpoint, map_location="cpu")
    saved = payload["state_dict"]
    fitted = {name: value.detach().clone() for name, value in model.state_dict().items()}
    for level in range(3):
        key = f"rq.vq_layers.{level}.embed.weight"
        assert torch.equal(saved[key], fitted[key])
        assert not torch.equal(saved[key], before.state_dict()[key])

    loaded = RQVAE(_cfg(), in_dim=8).eval()
    loaded.load_state_dict(saved)
    with torch.no_grad():
        reloaded_tokens = loaded.get_indices(embeddings).cpu().numpy().astype(np.int64)
    assert np.array_equal(reloaded_tokens, raw_tokens)
    assert np.array_equal(sid[:, :3], raw_tokens)
    assert np.array_equal(np.load(sid_path), sid)
    assert json.loads(json_path.read_text()) == {
        str(i): [int(x) for x in row] for i, row in enumerate(sid)
    }
    assert report["seed"] == 42
    assert len(report["levels"]) == 3

    reference, reference_tokens = _reference_fit(before, embeddings, seed=42)
    assert np.array_equal(reference_tokens, raw_tokens)
    for level in range(3):
        key = f"rq.vq_layers.{level}.embed.weight"
        assert torch.allclose(saved[key],
                              reference.state_dict()[key], atol=1e-6)

    # The fixture actually changes at least one original three-code SID.
    with torch.no_grad():
        initial_tokens = before.get_indices(embeddings).cpu().numpy()
    assert not np.array_equal(initial_tokens, raw_tokens)
