"""Checkpoint aliases declared by the model are not unexpected keys (Issue #998).

FlexCode stores compatibility aliases (``encoder.mlp.*``, ``rq.levels.*``,
``rq.vq_layers.*``) beside the canonical dual-branch weights.  The export check
must tolerate exactly the keys the model itself declares as aliases and still
refuse any other unexpected key or any missing key.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.research.stage2.export_check import load_into_model  # noqa: E402


class _FakeModel:
    def __init__(self, missing, unexpected, aliases):
        self._missing, self._unexpected, self._aliases = missing, unexpected, aliases

    def load_state_dict(self, state, strict=False):
        return self._missing, self._unexpected

    def semantic_aliases(self):
        return {name: None for name in self._aliases}


def test_declared_aliases_are_tolerated():
    model = _FakeModel([], ["encoder.mlp.1.weight", "rq.levels.0.embed.weight"],
                       ["encoder.mlp.1.weight", "rq.levels.0.embed.weight"])
    load_into_model(model, {})


def test_other_unexpected_keys_still_refuse():
    model = _FakeModel([], ["encoder.mlp.1.weight", "mystery.weight"],
                       ["encoder.mlp.1.weight"])
    with pytest.raises(SystemExit):
        load_into_model(model, {})


def test_missing_keys_still_refuse_even_with_aliases():
    model = _FakeModel(["decoder.weight"], ["encoder.mlp.1.weight"],
                       ["encoder.mlp.1.weight"])
    with pytest.raises(SystemExit):
        load_into_model(model, {})
