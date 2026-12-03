"""Issue #560: cumulative-prefix identity and hierarchical gradient tests."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402
import graphcoord as G  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _data(seed=0, n=6):
    torch.manual_seed(seed)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(n, 8)
    target = torch.randn(n, 32) * 0.2
    valid = torch.tensor([True, True, True, False, True, False])
    c = torch.tensor([-0.3, 0.0, 0.4, 0.7])
    s = torch.tensor([0.8, 1.0, 1.1, 0.9])
    return model, x, target, valid, c, s


def test_prefix_weights_are_fixed_convex_and_normalized():
    assert CV.PREFIX_WEIGHTS == (0.15, 0.35, 0.50)
    assert math.isclose(sum(CV.PREFIX_WEIGHTS), 1.0, abs_tol=1e-12)
    assert all(value > 0.0 for value in CV.PREFIX_WEIGHTS)


def test_final_prefix_is_the_public_quantized_tensor():
    model, x, _, _, _, _ = _data(1)
    _, _, _, _, quantized, prefixes = model(x, return_prefixes=True)
    assert len(prefixes) == 3
    assert torch.allclose(prefixes[-1], quantized)
    assert torch.allclose(prefixes[0], model.rq.vq_layers[0].embed_code(
        model.get_indices(x)[:, 0]))


def test_prefix_loss_is_the_weighted_sum_of_three_isogeo_losses():
    model, x, target, valid, c, s = _data(2)
    _, _, _, _, _, prefixes = model(x, return_prefixes=True)
    head = G.build_readout(32, 32)
    got = CV.iso_geodesic_prefix_loss(head, prefixes, target, valid, c, s, weight=1.0)
    terms = [CV.iso_geodesic_coordinate_loss(head, prefix, target, valid, c, s)
             for prefix in prefixes]
    expected = sum(weight * term for weight, term in zip(CV.PREFIX_WEIGHTS, terms))
    assert torch.allclose(got, expected, atol=1e-10, rtol=1e-10)


def test_prefix_loss_reaches_head_and_encoder_and_s2_changes_the_gradient():
    model, x, target, valid, c, s = _data(3)
    head = G.build_readout(32, 32)
    _, _, _, _, _, prefixes = model(x, return_prefixes=True)
    loss = CV.iso_geodesic_prefix_loss(head, prefixes, target, valid, c, s)
    loss.backward()
    encoder_grad = sum(float(parameter.grad.abs().sum())
                       for parameter in model.encoder.parameters()
                       if parameter.grad is not None)
    assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0.0
    assert encoder_grad > 0.0

    model2, x2, _, _, _, _ = _data(3)
    _, _, _, _, _, prefixes2 = model2(x2, return_prefixes=True)
    head2 = copy.deepcopy(head)
    loss_no_s2 = CV.iso_geodesic_prefix_loss(
        head2, prefixes2, target, valid, c, s, prefix_weights=(0.15, 0.0, 0.85))
    loss_no_s2.backward()
    assert not torch.allclose(head.weight.grad, head2.weight.grad)


def test_codebook_assignment_changes_prefixes():
    model, x, _, _, _, _ = _data(4)
    _, _, _, _, _, prefixes = model(x, return_prefixes=True)
    with torch.no_grad():
        model.rq.vq_layers[1].embed.weight += 0.5
    _, _, _, _, _, changed = model(x, return_prefixes=True)
    assert not torch.allclose(prefixes[1], changed[1])
