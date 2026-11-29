"""The batched item step must reproduce the serial accumulation exactly."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from model.model import RQVAE


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_sizes=[16],
        codebook_dim=8,
        dropout=0.0,
        codebook_num=3,
        codebook_size=16,
        vq_type="vq",
        beta=0.25,
        sk_epsilon=0.003,
        sk_iters=5,
        ema_decay=0.99,
        fix_code_embs=False,
    )


def _chunks(data: torch.Tensor, size: int) -> list[torch.Tensor]:
    return [data[i : i + size] for i in range(0, data.shape[0], size)]


def test_forward_chunks_matches_serial_accumulation() -> None:
    torch.manual_seed(0)
    cfg = _config()
    serial = RQVAE(cfg, in_dim=32)
    batched = copy.deepcopy(serial)
    data = torch.randn(23, 32)
    chunk_size = 8

    groups = _chunks(data, chunk_size)
    serial.zero_grad(set_to_none=True)
    serial_losses: list[float] = []
    for group in groups:
        reconstructed, quant_loss, _, _ = serial(group)
        loss, _ = serial.compute_loss(group, reconstructed, quant_loss)
        (loss / len(groups)).backward()
        serial_losses.append(float(loss.detach()))

    batched.zero_grad(set_to_none=True)
    _, total, recon, _, _ = batched.forward_chunks(data, chunk_size)
    total.backward()

    expected = sum(serial_losses) / len(serial_losses)
    assert abs(float(total.detach()) - expected) < 1e-5
    for name, param in serial.named_parameters():
        other = dict(batched.named_parameters())[name]
        assert param.grad is not None and other.grad is not None, name
        assert torch.allclose(param.grad, other.grad, atol=1e-5, rtol=1e-4), name


def test_forward_chunks_reads_each_chunk_separately() -> None:
    """A 16-row pool under the 8-row chunks must not collapse to one Sinkhorn regime."""
    torch.manual_seed(3)
    cfg = _config()
    model = RQVAE(cfg, in_dim=32)
    data = torch.randn(16, 32)
    _, total_chunked, _, _, _ = model.forward_chunks(data, 8)
    whole_reconstructed, _, _, _ = model(data)
    loss_whole, _ = model.compute_loss(data, whole_reconstructed, torch.zeros((), device=data.device))
    assert not torch.allclose(total_chunked.detach(), loss_whole.detach())
