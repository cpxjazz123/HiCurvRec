"""Issue #1037: single-card accumulation helpers and config-record ordering."""
import sys
from pathlib import Path
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def test_accumulation_steps_one_and_four_cards():
    assert T.accumulation_steps(1) == 4
    assert T.accumulation_steps(4) == 1


def test_accumulation_steps_rejects_indivisible_global_batch(monkeypatch):
    monkeypatch.setattr(T, "BATCH_SIZE_PER_RANK", 768)
    with pytest.raises(ValueError):
        T.accumulation_steps(4)


def test_optimizer_step_due_partial_group_flushes():
    got = [T.optimizer_step_due(i, 10, 4) for i in range(10)]
    assert got == [False, False, False, True, False, False, False, True, False, True]


def test_optimizer_step_due_exact_multiple():
    got = [T.optimizer_step_due(i, 8, 4) for i in range(8)]
    assert got == [False] * 3 + [True] + [False] * 3 + [True]


def test_accumulation_is_initialised_before_config_record():
    source = (TREE / "train_rqvae.py").read_text()
    assert "def accumulation_steps" in source
    assert "def optimizer_step_due" in source
    assert source.index("accumulation = accumulation_steps(world_size)") < source.index(
        "accumulation_steps={accumulation}"
    )
    assert source.index("accumulation = accumulation_steps(world_size)") < source.index(
        '"train_start"'
    )
