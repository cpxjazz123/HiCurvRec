"""Issue #370: mixed isolated/non-isolated anchor batches keep their row alignment."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import hop2diff as H  # noqa: E402
from model import RQVAE  # noqa: E402

ISOLATED = 1920


def _config():
    return SimpleNamespace(
        hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16), codebook_dim=8,
        dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
        sk_epsilon=-1.0, sk_iters=-1,
    )


def _setup():
    torch.manual_seed(11)
    embeddings = torch.randn(9922, 8)
    diffusion = H.TwoHopDiffusion(ROOT, embeddings, torch.device("cpu"))
    assert int(diffusion.targets.index[ISOLATED]) == -1
    return RQVAE(_config(), in_dim=8), diffusion


def test_mixed_batch_matches_valid_only_batch():
    model_a, diffusion = _setup()
    loss_a, stats_a = diffusion.loss(model_a, torch.tensor([0, 1, ISOLATED]), weight=1.0)
    model_b, _ = _setup()
    loss_b, stats_b = diffusion.loss(model_b, torch.tensor([0, 1]), weight=1.0)
    assert torch.isfinite(loss_a)
    assert float(loss_a) == float(loss_b)
    assert stats_a["twohop_valid_rows"] == stats_b["twohop_valid_rows"] == 2
    loss_a.backward()
    encoder = [p.grad for p in model_a.encoder.parameters() if p.grad is not None]
    assert encoder and any(float(g.abs().sum()) > 0 for g in encoder)


def test_all_isolated_batch_is_a_finite_zero_without_gradients():
    model, diffusion = _setup()
    loss, stats = diffusion.loss(model, torch.tensor([ISOLATED, 4449]), weight=1.0)
    assert float(loss) == 0.0 and stats["twohop_valid_rows"] == 0
    loss.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in model.parameters())


def test_single_valid_anchor_runs():
    model, diffusion = _setup()
    loss, stats = diffusion.loss(model, torch.tensor([0]), weight=1.0)
    assert torch.isfinite(loss) and stats["twohop_valid_rows"] == 1
