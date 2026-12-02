"""Issue 531 regression: the first optimisation window must be assigned after
the shared table is initialised.

The fault: the trainer computed the first window's hard codes from the
pre-initialisation table, then initialised it from the first batch, so the first
optimisation step optimised against codes that no longer matched the table.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from model.model import RQVAE  # noqa: E402

TRAINER = TREE / "train_rqvae.py"


def test_first_window_assignment_follows_the_table_init_in_the_source() -> None:
    source = TRAINER.read_text()
    guard_at = source.index("if epoch == 1 and not _initialised:")
    deferred_at = source.index("if window_codes is None:")
    assert deferred_at > guard_at
    # The deferred assignment must run after the init_codebook call.
    init_at = source.index("raw_module.init_codebook(batch)")
    assert deferred_at > init_at


def test_initialised_table_changes_the_assigned_codes() -> None:
    torch.manual_seed(0)
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_dim=8,
                          codebook_size=(16, 16, 16), beta=0.25, dropout=0.0,
                          vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                          sk_epsilon=-1.0, sk_iters=-1)
    model = RQVAE(cfg, in_dim=32)
    train = torch.randn(256, 32)
    x = torch.randn(128, 32)
    raw_before = model.rq._greedy_codes(model.encoder(x), False)
    with torch.no_grad():
        model.init_codebook(train)
    raw_after = model.rq._greedy_codes(model.encoder(x), False)
    assert raw_before.shape == raw_after.shape
    changed = int((raw_before != raw_after).sum().item())
    assert changed > 0, "initialisation must change at least some first codes"
