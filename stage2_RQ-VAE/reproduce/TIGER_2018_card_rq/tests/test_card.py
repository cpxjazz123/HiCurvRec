"""Issue #961 CARD NU-RQ-VAE tests: invertibility, gradients, lambda=0, reload."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402
from card import NonUniformTransform  # noqa: E402
from model.model import RQVAE  # noqa: E402


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


class CountingScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, *args, **kwargs):
        self.steps = -1
        super().__init__(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, sk_epsilon=0.0, sk_iters=0,
                           fix_code_embs=False)


def tiny_model(seed: int = 961):
    torch.manual_seed(seed)
    return RQVAE(tiny_config(), in_dim=8)


def tiny_loader(x: torch.Tensor | None = None):
    from torch.utils.data import DataLoader, TensorDataset
    if x is None:
        x = torch.randn(6, 8) * 0.1
    return DataLoader(TensorDataset(x), batch_size=2, shuffle=False)


def test_transform_is_invertible():
    torch.manual_seed(0)
    transform = NonUniformTransform(4)
    with torch.no_grad():
        transform.a_raw.uniform_(-0.5, 0.5)
        transform.b_raw.uniform_(-0.5, 0.5)
    z = torch.randn(256, 4) * 1.2
    y = transform(z)
    back = transform.inverse(y)
    assert torch.isfinite(back).all()
    assert float((back - z).detach().abs().max()) < 1e-4


def test_transform_is_monotonic_per_dimension():
    torch.manual_seed(1)
    transform = NonUniformTransform(3)
    with torch.no_grad():
        transform.a_raw.uniform_(-0.3, 0.3)
        transform.b_raw.uniform_(-0.3, 0.3)
    z = torch.linspace(-3.0, 3.0, 401).unsqueeze(1).repeat(1, 3)
    y = transform(z)
    for dim in range(3):
        assert torch.all(y[1:, dim] > y[:-1, dim])


def test_kuma_parameters_receive_gradient():
    model = tiny_model()
    batch = torch.randn(4, 8) * 0.1
    reconstructed, parts, _, _, _ = model(batch, return_nuq=True)
    loss, _ = trainer.CRITERION(reconstructed, batch, parts)
    loss.backward()
    assert model.nvq.a_raw.grad is not None
    assert model.nvq.b_raw.grad is not None
    assert float(model.nvq.a_raw.grad.abs().sum()) > 0
    assert float(model.nvq.b_raw.grad.abs().sum()) > 0


def test_lambda_zero_adds_nothing(monkeypatch):
    model_a = tiny_model(seed=11)
    model_b = copy.deepcopy(model_a)
    opt_a = CountingAdamW(model_a.parameters(), lr=1e-4)
    opt_b = CountingAdamW(model_b.parameters(), lr=1e-4)
    sch_a = CountingScheduler(opt_a, lambda step: 1.0)
    sch_b = CountingScheduler(opt_b, lambda step: 1.0)
    monkeypatch.setattr(trainer, "CARD_NUQ_WEIGHT", 0.0)
    torch.manual_seed(12)
    fixed = torch.randn(6, 8) * 0.1
    audit: dict = {}
    torch.manual_seed(12)
    trainer.train_epoch(model_a, tiny_loader(fixed), torch.device("cpu"), opt_a, sch_a,
                        0.0, audit=audit, audit_batches=1)
    torch.manual_seed(12)
    trainer.train_epoch(model_b, tiny_loader(fixed), torch.device("cpu"), opt_b, sch_b, 0.0)
    for name, value in model_a.state_dict().items():
        assert torch.equal(value, model_b.state_dict()[name]), name
    assert "nuq" not in audit["batches"][0]["losses"]


def test_per_batch_steps_and_nuq_audit():
    model = tiny_model()
    optimizer = CountingAdamW(model.parameters(), lr=1e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    audit: dict = {}
    stats = trainer.train_epoch(model, tiny_loader(), torch.device("cpu"),
                                optimizer, scheduler, 0.0, audit=audit,
                                audit_batches=2)
    assert optimizer.steps == 3 == scheduler.steps
    assert stats["steps"] == 3.0
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "quantization", "nuq"} <= set(first["losses"])
    assert {"reconstruction", "quantization", "nuq"} <= set(first["grad_norm_share"])


def test_export_codes_survive_checkpoint_reload():
    model = tiny_model()
    data = torch.randn(16, 8) * 0.1
    with torch.no_grad():
        first = model.get_indices(data)
    clone = tiny_model(seed=999)
    clone.load_state_dict(model.state_dict())
    clone.eval()
    with torch.no_grad():
        second = clone.get_indices(data)
    assert torch.equal(first, second)
    assert torch.equal(first, model(data)[3])


def test_config_pins_card_defaults():
    assert trainer.CARD_NUQ_WEIGHT == 1.0
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    assert trainer.LR == 1e-3
    assert trainer.EPOCHS == 1000
