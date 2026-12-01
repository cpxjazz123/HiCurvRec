"""Issue #369: Stage2 chooses its layout from the visible CUDA devices at startup."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as trainer  # noqa: E402


def _clear(monkeypatch):
    monkeypatch.delenv(trainer.SINGLE_GPU_ENV, raising=False)
    monkeypatch.delenv("RANK", raising=False)


def test_four_visible_cards_choose_ddp(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert trainer.resolve_single_gpu() is False


def test_one_to_three_cards_choose_single(monkeypatch):
    _clear(monkeypatch)
    for count in (1, 2, 3):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
        assert trainer.resolve_single_gpu() is True


def test_zero_cards_fail_closed(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    try:
        trainer.resolve_single_gpu()
    except RuntimeError:
        return
    raise AssertionError("zero visible cards must fail closed")


def test_explicit_single_wins_over_a_warm_rank_marker(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(trainer.SINGLE_GPU_ENV, "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert trainer.resolve_single_gpu() is True
