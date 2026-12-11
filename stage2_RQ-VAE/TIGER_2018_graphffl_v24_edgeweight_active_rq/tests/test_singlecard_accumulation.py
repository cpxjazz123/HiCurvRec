"""Issue #957 graphffl baseline calibration: gradient-accumulation plumbing for the single-card baseline calibration."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_accumulation_derives_global_4096():
    assert T.GLOBAL_BATCH_SIZE == 4096
    assert T.accumulation_steps(4) == 1
    assert T.accumulation_steps(2) == 2
    assert T.accumulation_steps(1) == 4
    for world in (1, 2, 4):
        assert T.BATCH_SIZE_PER_RANK * world * T.accumulation_steps(world) == 4096


def test_step_boundaries_include_the_remainder():
    due = [T.optimizer_step_due(i, 10, 4) for i in range(10)]
    assert due == [False, False, False, True, False, False, False, True, False, True]
    assert [i for i in range(7) if T.optimizer_step_due(i, 7, 4)] == [3, 6]


def test_accumulated_gradients_match_one_large_batch():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1, bias=True).double()
    x = torch.randn(16, 3, dtype=torch.float64)
    y = torch.randn(16, 1, dtype=torch.float64)
    plain = torch.nn.Linear(3, 1).double()
    plain.load_state_dict(model.state_dict())
    model.zero_grad()
    for lo in range(0, 16, 4):
        (model(x[lo:lo + 4]) - y[lo:lo + 4]).square().mean().div(4).backward()
    model_grad = [p.grad.detach().clone() for p in model.parameters()]
    plain.zero_grad()
    (plain(x) - y).square().mean().backward()
    for got, want in zip(model_grad, [p.grad for p in plain.parameters()]):
        assert torch.allclose(got, want, atol=1e-12, rtol=0.0)
