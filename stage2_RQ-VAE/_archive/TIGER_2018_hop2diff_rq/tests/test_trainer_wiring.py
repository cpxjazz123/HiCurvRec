"""Wiring regression for the issue #369 replacement.

The one-epoch entry check caught a stale ``BEHAVIOR_TEMPERATURE`` reference after the
old loss was removed; this test keeps that class of drift visible without training.
"""
from __future__ import annotations

from pathlib import Path
import sys

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as trainer  # noqa: E402


def test_old_mechanism_is_gone_and_new_one_is_wired():
    source = Path(trainer.__file__).read_text(encoding="utf-8")
    assert "BEHAVIOR_TEMPERATURE" not in source
    assert not hasattr(trainer, "behavior_contrastive_loss")
    assert not hasattr(trainer, "_residuals_with_trace")
    assert "TwoHopDiffusion" in source
    assert trainer.ARM_NAME == "TIGER_2018_hop2diff_rq"


def test_ramp_gates_the_new_term():
    assert trainer.behavior_weight(1) == 0.0
    assert trainer.behavior_weight(500) == 0.0
    assert abs(trainer.behavior_weight(1000) - trainer.BEHAVIOR_WEIGHT_MAX) < 1e-12


def test_epoch_stats_merge_has_one_kl_key():
    merged = trainer._epoch_stats(0.1, {"twohop_kl": 0.2, "l1_soft_conf": 0.5})
    assert merged["twohop_kl"] == 0.1
    assert merged["l1_soft_conf"] == 0.5
    assert list(merged).count("twohop_kl") == 1
