"""Issue #790: a saved AdaSID candidate must export the same hard SID after reload."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=[32, 16], codebook_dim=8, codebook_num=3, codebook_size=16,
        vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=10, dropout=0.0,
    )


def test_saved_checkpoint_reload_exports_identical_sids(tmp_path):
    torch.manual_seed(7)
    model = RQVAE(_config(), in_dim=24)
    model.eval()
    x = torch.randn(13, 24)
    before = model.get_indices(x).cpu()
    path = tmp_path / "adasid.pt"
    torch.save({"state_dict": model.state_dict()}, path)

    torch.manual_seed(99)  # a different init must not leak into the reload
    loaded = RQVAE(_config(), in_dim=24)
    payload = torch.load(path, map_location="cpu")
    loaded.load_state_dict(payload["state_dict"])
    loaded.eval()
    after = loaded.get_indices(x).cpu()
    assert torch.equal(before, after)
    assert int((before != after).sum()) == 0


def test_forward_latent_and_get_indices_share_the_same_hard_codes():
    torch.manual_seed(11)
    model = RQVAE(_config(), in_dim=24)
    model.eval()
    x = torch.randn(9, 24)
    _, _, _, tokens, _, _ = model(x, return_latent=True)
    exported = model.get_indices(x)
    assert torch.equal(tokens, exported)
