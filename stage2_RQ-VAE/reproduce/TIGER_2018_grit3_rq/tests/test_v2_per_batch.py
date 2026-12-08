"""Issue #936: GRIT-VQ v2 optimises per mini-batch with the paper's groups.

The old tree accumulated every chunk and stepped once per epoch with one
learning rate.  These tests pin the per-batch step, the (M, W, E) parameter
groups with their paper learning rates, and the spectral bound range.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from losses import build_loss  # noqa: E402
from model.layers import GritVQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402

DEVICE = torch.device("cpu")


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_num=2, codebook_size=(8, 8),
                             codebook_dim=4, dropout=0.0, beta=0.25, vq_type="grit",
                             ema_decay=0.99, fix_code_embs=False,
                             sk_epsilon=-1.0, sk_iters=-1)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    with torch.no_grad():
        for layer in model.rq.vq_layers:
            layer.embed.weight.normal_()
    return model


class _CountingSGD(torch.optim.SGD):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


def test_one_optimizer_step_per_mini_batch_with_scale_audit():
    torch.manual_seed(1)
    data = torch.randn(5, 8)
    model = _model()
    optimizer = _CountingSGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    loader = DataLoader(TensorDataset(data), batch_size=2, shuffle=False)
    audit = {"batches": []}
    stats = train_rqvae.train_epoch(
        model=model, loader=loader, criterion=build_loss(SimpleNamespace(beta=0.25)),
        optimizer=optimizer, scheduler=scheduler, device=DEVICE,
        epoch=1, grad_clip=0.0, scale_audit=audit,
    )
    assert len(loader) == 3
    assert optimizer.steps == 3
    assert stats["steps"] == 3
    assert len(audit["batches"]) == 3
    for batch in audit["batches"]:
        assert {"reconstruction", "quantization"} <= set(batch["losses"])
        assert {"reconstruction", "quantization"} <= set(batch["grad_norm_share"])


def test_paper_parameter_groups_and_learning_rates():
    model = _model()
    optimizer = train_rqvae.build_optimizer(model)
    assert isinstance(optimizer, torch.optim.Adam)
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"mix", "transform", "base"}
    assert groups["mix"]["lr"] == 1e-3
    assert groups["transform"]["lr"] == 2e-3
    assert groups["base"]["lr"] == 5e-4
    assert {id(p) for p in groups["mix"]["params"]} == {
        id(layer.mix_a) for layer in model.rq.vq_layers
    } | {id(layer.mix_b) for layer in model.rq.vq_layers}
    assert {id(p) for p in groups["transform"]["params"]} == {
        id(layer.transform.weight) for layer in model.rq.vq_layers
    }
    grouped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert grouped == {id(p) for p in model.parameters()}


def test_spectral_bound_is_in_the_paper_range():
    layer = GritVQLayer(16, 8)
    assert layer.spectral_bound == 2.0
    with torch.no_grad():
        layer.transform.weight.mul_(20.0)
    sigma = torch.linalg.matrix_norm(layer.effective_w(), ord=2)
    assert float(sigma) <= 2.0 + 1e-5

def test_generic_weight_init_keeps_the_grit_transform_identity():
    model = _model()
    with torch.no_grad():
        for layer in model.rq.vq_layers:
            layer.transform.weight.copy_(torch.eye(layer.dim))
    train_rqvae.initialize_tiger_weights(model)
    for layer in model.rq.vq_layers:
        assert torch.allclose(layer.transform.weight, torch.eye(layer.dim), atol=1e-6)

def test_reconstruction_uses_per_item_squared_l2_not_coordinate_mse():
    from losses.reconstruction import reconstruction_loss
    target = torch.randn(4, 8, dtype=torch.float64)
    reconstructed = target + 0.1 * torch.randn(4, 8, dtype=torch.float64)
    got = reconstruction_loss(reconstructed, target)
    expected = (reconstructed - target).pow(2).sum(1).mean()
    mse = torch.nn.functional.mse_loss(reconstructed, target)
    assert torch.allclose(got, expected, atol=1e-12)
    assert torch.allclose(got, mse * target.shape[1], atol=1e-12)


def test_usage_floor_is_active_when_codes_collapse():
    model = _model()
    layer = model.rq.vq_layers[0]
    with torch.no_grad():
        layer.embed.weight.copy_(torch.ones_like(layer.embed.weight))
        layer.mix_a.zero_()
        layer.mix_b.zero_()
    x = torch.randn(8, 4)
    layer(x)
    assert float(layer.last_usage_loss) > 0.5
