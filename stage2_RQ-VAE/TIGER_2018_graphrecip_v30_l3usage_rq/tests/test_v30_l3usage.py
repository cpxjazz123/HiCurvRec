"""Issue #1070: L3-only usage entropy with a stop-gradient."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import v30_l3usage as V30  # noqa: E402


class ToyLayer(torch.nn.Module):
    def __init__(self, k=4, dim=4):
        super().__init__()
        self.embed = torch.nn.Parameter(torch.eye(k, dim))

    def get_code_embs(self):
        return self.embed


def test_usage_loss_is_zero_at_uniform_and_strength_zero():
    layer = ToyLayer()
    z = torch.zeros(8, 4)
    loss = V30.usage_loss(z, layer, strength=0.0)
    assert float(loss) == 0.0 and not loss.requires_grad
    # Equal code vectors make soft usage exactly uniform at any finite temperature.
    layer.embed.data.copy_(torch.zeros_like(layer.embed.data))
    loss = V30.usage_loss(torch.randn(8, 4), layer, strength=1.0)
    assert abs(float(loss)) < 1e-5


def test_usage_loss_is_positive_for_skewed_usage():
    layer = ToyLayer()
    # z near code 0 => usage is skewed; the entropy gap must be positive.
    z = torch.zeros(16, 4) + torch.tensor([0.01, 0.0, 0.0, 0.0])
    loss = V30.usage_loss(z, layer, strength=1.0)
    assert float(loss) > 0.0


def test_stop_gradient_keeps_input_and_other_parameters_clean():
    layer = ToyLayer()
    z = torch.randn(16, 4, requires_grad=True)
    other = torch.nn.Parameter(torch.ones(4))
    loss = V30.usage_loss(z, layer, strength=1.0)
    loss.backward()
    assert z.grad is None
    assert other.grad is None
    assert layer.embed.grad is not None
    assert float(layer.embed.grad.abs().sum()) > 0.0


def test_usage_loss_normalization_is_batch_mean_not_sum():
    layer = ToyLayer()
    z = torch.randn(16, 4)
    doubled = torch.cat([z, z], dim=0)
    a = float(V30.usage_loss(z, layer, strength=1.0))
    b = float(V30.usage_loss(doubled, layer, strength=1.0))
    assert abs(a - b) < 1e-6


def test_usage_stats_known_counts_and_collision():
    tokens = np.asarray([[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 2]], dtype=np.int64)
    s = V30.usage_stats(tokens, 4)
    assert s["l3_unique"] == 3
    assert s["l3_max_bucket"] == 2
    assert s["distinct_trigrams"] == 3
    assert abs(s["trigram_collision"] - 0.25) < 1e-12
    assert s["l3_entropy"] > 0.0


def test_capture_is_detached_and_non_mutating():
    class M(torch.nn.Module):
        def forward(self, x):
            return x

    layer = M()
    cap = V30.Capture(layer)
    x = torch.randn(3, 4, requires_grad=True)
    y = layer(x)
    assert cap.last is not None and not cap.last.requires_grad
    assert torch.equal(cap.last, x.detach())
    assert y.requires_grad
    cap.close()


def test_target_identity_is_unchanged():
    identity = json.loads((TREE / "target_identity.json").read_text())
    target = ROOT / identity["path"]
    assert target.is_file()
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    # v30 never builds or writes a target; the frozen file remains the Phase-1 one.
    assert digest == identity["sha256"] == "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
