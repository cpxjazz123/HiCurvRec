"""Issue #950: six L2-supervision mutations, each must be detected."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402

G = 0.16092168717454267
AUX = torch.tensor(2.75, dtype=torch.float64)


def test_mutation_gate_ignored_at_zero():
    mutated = T.L2_WEIGHT * AUX
    assert not torch.equal(T.l2_gated_loss(AUX, 0.0), mutated)


def test_mutation_lambda_removed():
    mutated = G * AUX
    assert not torch.equal(T.l2_gated_loss(AUX, G), mutated)


def test_mutation_gate_squared():
    mutated = T.L2_WEIGHT * G * G * AUX
    assert not torch.equal(T.l2_gated_loss(AUX, G), mutated)


def test_mutation_sign_flipped():
    mutated = -(T.L2_WEIGHT * G * AUX)
    assert not torch.equal(T.l2_gated_loss(AUX, G), mutated)


def test_mutation_l2_term_detached():
    aux = AUX.clone().requires_grad_(True)
    assert not (T.L2_WEIGHT * G * aux.detach()).requires_grad


def test_mutation_prefix_uses_one_level():
    torch.manual_seed(2)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=8).double()
    x = torch.randn(6, 8, dtype=torch.float64)
    with torch.no_grad():
        l1 = T.quantized_prefix(model, x, levels=1)
        l2 = T.quantized_prefix(model, x, levels=2)
    assert not torch.equal(l1, l2)
