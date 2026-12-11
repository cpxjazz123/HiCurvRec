"""The export check must feed a tree that needs extra inference inputs (Issue #998).

FlexCode's ``get_indices`` takes semantic, collaborative and popularity tensors;
the generic semantic-only call raised and Stage 3 could not start.  The helper
standardises with the checkpoint's own statistics and loads the two extra inputs
from the tree's trainers; trees with a semantic-only signature are unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.stage2_identity.export_check import prepare_model_inputs  # noqa: E402


class _Trainer:
    def load_collaborative(self):
        return np.ones((3, 2), dtype=np.float32) * 2.0

    def item_popularity(self):
        return np.array([1.0, 2.0, 3.0], dtype=np.float32)


def test_semantic_only_signature_is_unchanged():
    vectors = torch.from_numpy(np.arange(6, dtype=np.float32).reshape(3, 2))
    out, extra = prepare_model_inputs(_Trainer(), {"sem": None}, {}, vectors)
    assert torch.equal(out, vectors) and extra == {}


def test_extra_inputs_are_standardised_from_the_checkpoint_stats():
    vectors = torch.from_numpy(np.full((3, 2), 3.0, dtype=np.float32))
    payload = {"flexcode": {"input_stats": {
        "semantic_mean": np.ones(2, dtype=np.float32),
        "semantic_std": np.full(2, 2.0, dtype=np.float32),
        "collaborative_mean": np.zeros(2, dtype=np.float32),
        "collaborative_std": np.ones(2, dtype=np.float32)}}}
    out, extra = prepare_model_inputs(
        _Trainer(), {"sem": None, "col": None, "pop": None}, payload, vectors)
    assert torch.allclose(out, torch.ones(3, 2))
    assert torch.allclose(extra["col"], torch.full((3, 2), 2.0))
    assert torch.equal(extra["pop"], torch.tensor([1.0, 2.0, 3.0]))


def test_missing_loader_fails_closed():
    vectors = torch.zeros(3, 2)
    try:
        prepare_model_inputs(object(), {"sem": None, "col": None}, {}, vectors)
    except SystemExit as exc:
        assert "collaborative" in str(exc)
    else:
        raise AssertionError("a required extra input without a loader must refuse")
