"""Parallel Stage2: different arms coexist, the same arm stays single.

Owner rule 2026-11-29 (CLAUDE.md §19d0b0b): several Stage2 candidates may run at once; only a
second run of one arm is refused, and every arm gets a deterministic master port so two
torchrun rendezvous do not share a bind.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.research.stage2 import launcher  # noqa: E402


def test_arm_of_reads_the_live_tree_and_the_frozen_snapshot(tmp_path):
    live = tmp_path / "TIGER_live_rq" / "train_rqvae.py"
    live.parent.mkdir(parents=True)
    live.write_text("")
    frozen = tmp_path / "_runs" / "stage2_x" / "TIGER_frozen_rq" / "src" / "execution_entry.py"
    frozen.parent.mkdir(parents=True)
    frozen.write_text("")
    assert launcher.arm_of(live) == "TIGER_live_rq"
    assert launcher.arm_of(frozen) == "TIGER_frozen_rq"


def test_two_arms_take_their_own_locks(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "SERIAL_LOCK", tmp_path / "stage2_serial.lock")
    lock_a = launcher.serial_lock_for("TIGER_arm_a")
    lock_b = launcher.serial_lock_for("TIGER_arm_b")
    assert lock_a != lock_b
    launcher.acquire_serial(lock_a, pid=1111, alive=lambda pid: True, label="TIGER_arm_a")
    launcher.acquire_serial(lock_b, pid=2222, alive=lambda pid: True, label="TIGER_arm_b")
    assert "1111" in lock_a.read_text() and "2222" in lock_b.read_text()


def test_the_same_arm_is_still_single(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "SERIAL_LOCK", tmp_path / "stage2_serial.lock")
    lock = launcher.serial_lock_for("TIGER_arm_a")
    launcher.acquire_serial(lock, pid=1111, alive=lambda pid: True, label="TIGER_arm_a")
    with pytest.raises(launcher.LaunchRefused) as refused:
        launcher.acquire_serial(lock, pid=2222, alive=lambda pid: True, label="TIGER_arm_a")
    assert "different arms" in str(refused.value)


def test_each_arm_port_is_deterministic_and_derived_from_the_frozen_base():
    from tools.research.stage2 import contract
    first = launcher.stage2_port_for("TIGER_arm_a")
    assert first == launcher.stage2_port_for("TIGER_arm_a")
    assert contract.STAGE2_PORT <= first < contract.STAGE2_PORT + 1000
    assert launcher.stage2_port_for("TIGER_arm_a") != launcher.stage2_port_for("TIGER_arm_b")
