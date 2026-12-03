"""Issue #522 regression: a rank-0-only forward must not enter a DDP collective."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402
import train_rqvae as T  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(8,), codebook_dim=8, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def test_guard_suppresses_the_codebook_collective_while_inside():
    torch.manual_seed(47)
    model = RQVAE(_config(), in_dim=8)
    x = torch.randn(6, 8)
    with mock.patch.object(L.distributed, "is_initialized", return_value=True), \
            mock.patch.object(L.distributed, "all_reduce",
                              side_effect=AssertionError("collective inside rank-0 forward")):
        with T._rank0_rq_inference(model):
            model(x, return_quantized=True)
        with pytest.raises(AssertionError):
            model(x, return_quantized=True)
