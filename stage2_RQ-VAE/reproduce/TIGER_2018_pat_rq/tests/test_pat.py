"""Issue #959 PAT tests: EMA/half-life, Top-K softmax, stop-gradient, lambda=0.

These are mechanism tests on the real model and the real ``train_epoch``; no
formal Stage2 is started.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402
from pat import PATRegularizer  # noqa: E402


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


def tiny_model(seed: int = 959):
    torch.manual_seed(seed)
    return RQVAE(tiny_config(), in_dim=8)


def tiny_loader(with_ids: bool = True, x: torch.Tensor | None = None):
    from torch.utils.data import DataLoader, TensorDataset
    if x is None:
        x = torch.randn(6, 8) * 0.1
    ds = TensorDataset(x, torch.arange(6)) if with_ids else TensorDataset(x)
    return DataLoader(ds, batch_size=2, shuffle=False)


def test_ema_update_and_half_life():
    pat = PATRegularizer(2, (8, 8), lam=1e-3, tau=1.0, k_c=2, corpus_items=8)
    layers = tiny_model().rq.vq_layers
    model = tiny_model()
    batch = torch.randn(2, 8) * 0.1
    encoded = model.encoder(batch)
    codes = torch.zeros(2, 2, dtype=torch.long)
    pop = torch.ones(2)
    _, _, info = pat(encoded, codes, pop, layers)
    rho = 2.0 ** (-2.0 / 8.0)
    expected = rho * (1.0 / 8.0) + (1.0 - rho) * 1.0
    assert abs(float(pat.ema[0, 0]) - expected) < 1e-7
    assert abs(float(pat.ema[0, 1]) - rho / 8.0) < 1e-7
    assert info["levels"][0]["rho"] == rho

    # After H=8 items (4 batches of 2), the initial 1/M mass halves.
    pat2 = PATRegularizer(1, (8,), lam=1e-3, tau=1.0, k_c=2, corpus_items=8)
    for _ in range(4):
        pat2(encoded, torch.zeros(2, 1, dtype=torch.long), torch.ones(2),
             layers[:1])
    assert abs(float(pat2.ema[0, 0]) - (0.5 / 8.0 + 0.5)) < 1e-6
    for k in range(1, 8):
        assert abs(float(pat2.ema[0, k]) - 0.5 / 8.0) < 1e-6


def test_topk_softmax_support_and_hard_limit():
    pat = PATRegularizer(1, (16,), lam=1e-3, tau=1.0, k_c=3, corpus_items=16)
    distances = torch.tensor([[0.1, 5.0, 0.2, 3.0, 0.3, 9.0, 7.0, 8.0,
                               6.0, 4.0, 2.0, 1.0, 0.4, 0.5, 0.6, 0.7]])
    q, idx = pat.soft_assignment(distances)
    assert q.shape == (1, 3)
    assert abs(float(q.sum()) - 1.0) < 1e-7
    assert set(idx[0].tolist()) == {0, 2, 4}
    cold = PATRegularizer(1, (16,), lam=1e-3, tau=1e-6, k_c=3, corpus_items=16)
    q_cold, idx_cold = cold.soft_assignment(distances)
    winner = int(idx_cold[0][int(q_cold.argmax())])
    assert winner == int(distances.argmin())
    assert float(q_cold.max()) > 0.999999


def test_stop_gradient_and_encoder_gradient():
    model = tiny_model()
    pat = PATRegularizer(2, (8, 8), lam=1e-2, tau=1.0, k_c=2, corpus_items=8)
    with torch.no_grad():  # a uniform readout makes b=0 and the gradient vanish
        pat.ema[:, 0].mul_(2.0)
    batch = torch.randn(4, 8) * 0.1
    encoded = model.encoder(batch)
    encoded.retain_grad()
    _, _, _, codes, _ = model.forward_with_latent(batch)
    weighted, raw, _ = pat(encoded, codes, torch.ones(4), model.rq.vq_layers)
    assert weighted.requires_grad
    assert not pat.ema.requires_grad  # sg(E): the EMA buffer receives no gradient
    weighted.backward()
    assert encoded.grad is not None and float(encoded.grad.abs().sum()) > 0


def test_forward_with_latent_matches_forward():
    model = tiny_model()
    model.eval()
    batch = torch.randn(4, 8) * 0.1
    with torch.no_grad():
        rec_a, parts_a, unused_a, tokens_a = model(batch)
        rec_b, parts_b, unused_b, tokens_b, encoded = model.forward_with_latent(batch)
    assert torch.equal(rec_a, rec_b)
    assert torch.equal(tokens_a, tokens_b)
    assert unused_a == unused_b
    assert torch.equal(encoded, model.encoder(batch))


def test_lambda_zero_is_bitwise_baseline_path():
    model_a = tiny_model(seed=7)
    model_b = tiny_model(seed=7)
    opt_a = CountingAdamW(model_a.parameters(), lr=1e-4)
    opt_b = CountingAdamW(model_b.parameters(), lr=1e-4)
    sch_a = CountingScheduler(opt_a, lambda step: 1.0)
    sch_b = CountingScheduler(opt_b, lambda step: 1.0)
    torch.manual_seed(11)
    fixed = torch.randn(6, 8) * 0.1
    loader_a = tiny_loader(with_ids=False, x=fixed)
    loader_b = tiny_loader(with_ids=True, x=fixed)
    pop = torch.ones(8)
    trainer.train_epoch(model_a, loader_a, torch.device("cpu"), opt_a, sch_a, 0.0)
    trainer.train_epoch(model_b, loader_b, torch.device("cpu"), opt_b, sch_b, 0.0,
                        pat=None, pop_bar=pop)
    for name, value in model_a.state_dict().items():
        assert torch.equal(value, model_b.state_dict()[name]), name
    assert opt_a.steps == opt_b.steps == 3


def test_per_batch_steps_and_pat_audit():
    model = tiny_model()
    optimizer = CountingAdamW(model.parameters(), lr=1e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    pat = PATRegularizer(2, (8, 8), lam=1e-4, tau=1.0, k_c=2, corpus_items=8)
    audit: dict = {}
    stats = trainer.train_epoch(model, tiny_loader(True), torch.device("cpu"),
                                optimizer, scheduler, 0.0, audit=audit,
                                audit_batches=2, pat=pat, pop_bar=torch.ones(8))
    assert optimizer.steps == 3 == scheduler.steps
    assert stats["steps"] == 3.0
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "quantization", "pat_pop"} <= set(first["losses"])
    assert {"reconstruction", "quantization", "pat_pop"} <= set(first["grad_norm_share"])


def test_config_pins_pat_defaults():
    assert trainer.PAT_LAMBDA == 1e-5
    assert trainer.PAT_TAU == 1.0
    assert trainer.PAT_KC == 32
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    assert trainer.LR == 1e-3
    assert trainer.EPOCHS == 1000
