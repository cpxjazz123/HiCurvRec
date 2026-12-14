"""Issue #1181: completion receipts mirror the trainer protocol and pin the git HEAD."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.stage2_runtime import service  # noqa: E402


def test_completion_protocol_comes_from_single_card_train_start(tmp_path):
    metrics = tmp_path / "training_metrics.jsonl"
    metrics.write_text(json.dumps({
        "event": "train_start",
        "world_size": 1,
        "batch_size_per_rank": 1024,
        "gradient_accumulation_steps": 4,
        "global_batch_size": 4096,
        "seed": None,
    }) + "\n", encoding="utf-8")
    protocol = service._completion_protocol(metrics)
    assert protocol == {
        "world_size": 1,
        "batch_size_per_rank": 1024,
        "gradient_accumulation_steps": 4,
        "global_batch_size": 4096,
        "seed": None,
    }


def test_completion_protocol_does_not_use_gpu_probe_world_size(tmp_path):
    metrics = tmp_path / "training_metrics.jsonl"
    metrics.write_text(json.dumps({
        "event": "train_start",
        "world_size": 1,
        "batch_size_per_rank": 1024,
        "gradient_accumulation_steps": 4,
        "global_batch_size": 4096,
        "seed": None,
    }) + "\n", encoding="utf-8")
    assert service._completion_protocol(metrics)["world_size"] == 1


def test_git_head_is_fail_closed_and_a_full_sha():
    head = service._require_git_head()
    assert len(head) == 40
    int(head, 16)

def test_missing_git_metadata_fails_closed(monkeypatch):
    monkeypatch.setattr(service, "_git_head", lambda: None)
    with pytest.raises(RuntimeError):
        service._require_git_head()
