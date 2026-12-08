"""Issue #931: QuaSID v2 trains one optimizer step per mini-batch.

The previous tree accumulated all reconstruction chunks, ran one pair batch and
called ``optimizer.step()`` once per epoch.  The paper optimises per batch, so
these tests pin the step frequency and the per-step re-sampling of the QuaSID
pair batch.  They also pin the scale-audit hook used for the v2 evidence.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model.model import RQVAE  # noqa: E402

DEVICE = torch.device("cpu")


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    return RQVAE(config, in_dim=8)


def _data():
    torch.manual_seed(1)
    return torch.tensor([[1.0] * 8, [0.1] * 8, [2.0] * 8,
                         [1.2] * 8, [0.3] * 8])


class _CountingSGD(torch.optim.SGD):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


def _fixture(monkeypatch):
    data = _data()
    model = _model()
    optimizer = _CountingSGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    loader = DataLoader(TensorDataset(data), batch_size=2, shuffle=False)
    swing = np.asarray([[0, 1], [2, 3]], dtype=np.int64)
    calls = {"dual": 0, "hamr": 0}
    dual = train_rqvae.dual_tower_loss
    hamr = train_rqvae.hamr_loss

    def counted_dual(*args, **kwargs):
        calls["dual"] += 1
        return dual(*args, **kwargs)

    def counted_hamr(*args, **kwargs):
        calls["hamr"] += 1
        return hamr(*args, **kwargs)

    monkeypatch.setattr(train_rqvae, "dual_tower_loss", counted_dual)
    monkeypatch.setattr(train_rqvae, "hamr_loss", counted_hamr)
    return model, optimizer, scheduler, loader, data, swing, calls


def test_one_optimizer_step_and_one_pair_batch_per_mini_batch(monkeypatch):
    model, optimizer, scheduler, loader, data, swing, calls = _fixture(monkeypatch)
    audit = {"batches": []}
    stats = train_rqvae.train_epoch(
        model=model, raw_module=model, loader=loader,
        criterion=train_rqvae.CRITERION, optimizer=optimizer,
        scheduler=scheduler, all_embeddings=data, swing=swing,
        device=DEVICE, epoch=1, grad_clip=0.0, scale_audit=audit,
    )
    # 5 items, batch 2 -> three mini-batches, hence three updates and three
    # freshly sampled pair batches (the old path did both once per epoch).
    assert len(loader) == 3
    assert optimizer.steps == 3
    assert calls["dual"] == 3 and calls["hamr"] == 3
    assert stats["steps"] == 3
    assert len(audit["batches"]) == 3
    for batch in audit["batches"]:
        assert {"reconstruction", "quantization", "cl", "hamr"} <= set(batch["losses"])
        assert {"reconstruction", "quantization", "cl", "hamr"} <= set(
            batch["grad_norm_share"])
