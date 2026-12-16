"""Issue #1073: full-SID trigram discriminability with a stop-gradient."""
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
import v32_trigram as V32  # noqa: E402


class ToyLayer(torch.nn.Module):
    def __init__(self, k=4, dim=4):
        super().__init__()
        self.embed = torch.nn.Parameter(torch.eye(k, dim))

    def get_code_embs(self):
        return self.embed


def _uniform_case():
    layer = ToyLayer()
    layer.embed.data.copy_(torch.zeros_like(layer.embed.data))
    z = torch.randn(8, 4)
    prefix = torch.zeros(8, 2, dtype=torch.long)
    return z, prefix, layer


def test_uniform_usage_has_zero_gap_and_strength_zero_is_exact():
    z, prefix, layer = _uniform_case()
    assert abs(float(V32.soft_trigram_loss(z, prefix, layer, strength=1.0))) < 1e-5
    out = V32.soft_trigram_loss(z, prefix, layer, strength=0.0)
    assert float(out) == 0.0 and not out.requires_grad


def test_skewed_usage_is_positive():
    layer = ToyLayer()
    z = torch.zeros(16, 4) + torch.tensor([0.01, 0.0, 0.0, 0.0])
    prefix = torch.zeros(16, 2, dtype=torch.long)
    assert float(V32.soft_trigram_loss(z, prefix, layer, strength=1.0)) > 0.0


def test_stop_gradient_keeps_input_and_non_l3_parameters_clean():
    layer = ToyLayer()
    z = torch.randn(16, 4, requires_grad=True)
    other = torch.nn.Parameter(torch.ones(4))
    prefix = torch.zeros(16, 2, dtype=torch.long)
    loss = V32.soft_trigram_loss(z, prefix, layer, strength=1.0)
    loss.backward()
    assert z.grad is None
    assert other.grad is None
    assert layer.embed.grad is not None
    assert float(layer.embed.grad.abs().sum()) > 0.0


def test_batch_mean_normalization():
    layer = ToyLayer()
    z = torch.randn(16, 4)
    prefix = torch.zeros(16, 2, dtype=torch.long)
    a = float(V32.soft_trigram_loss(z, prefix, layer, strength=1.0))
    b = float(V32.soft_trigram_loss(torch.cat([z, z]), torch.cat([prefix, prefix]), layer, strength=1.0))
    assert abs(a - b) < 1e-6


def test_stats_known_trigrams():
    tokens = np.asarray([[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.int64)
    s = V32.trigram_stats(tokens, 4)
    assert s["items"] == 4
    assert s["distinct_trigrams"] == 3
    assert abs(s["trigram_collision"] - 0.25) < 1e-12
    assert s["max_trigram_bucket"] == 2
    assert s["prefixes"] == 2


def test_capture_is_detached():
    class M(torch.nn.Module):
        def forward(self, x):
            return x

    layer = M()
    cap = V32.Capture(layer)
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
    assert hashlib.sha256(target.read_bytes()).hexdigest() == identity["sha256"] == "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
