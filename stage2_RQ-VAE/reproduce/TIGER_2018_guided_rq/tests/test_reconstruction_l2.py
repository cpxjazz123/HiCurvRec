"""Issue #696: Guided SID uses per-item reconstruction squared L2.

Reference: Guided SID arXiv:2609.22227v1 §3.1/§3.2 and Figure 1 gives the
per-item reconstruction term ||z - z_hat||^2, which also drives the forced
attribute-bucket first-level code vector.  The candidate used F.mse_loss,
which additionally averages over the D input coordinates.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from losses import build_loss, quantization_total, reconstruction_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _reference(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    squared = (reconstructed - target) ** 2
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.copy_(torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]))
        model.rq.vq_layers[1].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight.zero_()
    return model


def _target():
    return torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75],
         [0.25, -0.5, 1.0, 0.0, -1.0, 0.25, 0.5, 0.0]],
        dtype=torch.float32)


def test_per_item_squared_l2_values_and_old_scale():
    torch.manual_seed(0)
    for shape in ((5, 2), (4, 7)):
        reconstructed = torch.randn(*shape, dtype=torch.float64)
        target = torch.randn(*shape, dtype=torch.float64)
        got = reconstruction_loss(reconstructed, target)
        ref = _reference(reconstructed, target)
        mse = F.mse_loss(reconstructed, target)
        assert abs(float(got) - float(ref)) <= 1e-12
        assert abs(float(mse) * shape[-1] - float(ref)) <= 1e-12
        assert float(got) > float(mse) + 1e-6


def test_per_item_squared_l2_direct_gradient():
    torch.manual_seed(1)
    target = torch.randn(5, 7, dtype=torch.float64)
    reconstructed = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    loss = reconstruction_loss(reconstructed, target)
    loss.backward()
    ref_input = reconstructed.detach().clone().requires_grad_(True)
    ref = _reference(ref_input, target)
    ref.backward()
    assert abs(float(loss) - float(ref)) <= 1e-12
    assert torch.allclose(reconstructed.grad, ref_input.grad, atol=1e-12)


def test_real_forced_first_code_reconstruction_gradient():
    model = _model()
    target = _target()
    first_codes = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    reconstructed, parts, _, tokens = model(target, first_codes=first_codes)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    total, components = criterion(reconstructed, target, parts)
    ref = _reference(reconstructed, target)
    mse = F.mse_loss(reconstructed, target)

    assert torch.equal(tokens[:, 0], first_codes)
    assert abs(float(components["reconstruction"]) - float(ref)) <= 1e-6
    assert abs(float(mse) * target.shape[1] - float(ref)) <= 1e-6
    assert float(components["reconstruction"]) > float(mse) + 1e-6
    assert torch.equal(components["quantization"],
                       quantization_total(parts, 0.25))
    assert torch.isfinite(total)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = {name: param.grad.clone() for name, param in model.named_parameters()
           if param.grad is not None}
    first_grad = model.rq.vq_layers[0].embed.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    ref.backward()
    expected = {name: param.grad.clone() for name, param in model.named_parameters()
                if param.grad is not None}
    expected_first = model.rq.vq_layers[0].embed.weight.grad.clone()

    assert set(got) == set(expected)
    assert max(float((got[name] - expected[name]).abs().max()) for name in got) <= 1e-6
    assert torch.allclose(first_grad, expected_first, atol=1e-6)
    # The forced rows 0, 1, 2 receive reconstruction gradient; row 3 is unused.
    assert first_grad[0].abs().sum() > 0
    assert first_grad[1].abs().sum() > 0
    assert first_grad[2].abs().sum() > 0
    assert torch.count_nonzero(first_grad[3]) == 0
    # Encoder and decoder are still on the real reconstruction path.
    assert any(name.startswith("encoder.") and param.grad is not None
               and param.grad.abs().sum() > 0 for name, param in model.named_parameters())
    assert any(name.startswith("decoder.") and param.grad is not None
               and param.grad.abs().sum() > 0 for name, param in model.named_parameters())
