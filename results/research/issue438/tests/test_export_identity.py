"""Issue #439: the guided export rejects non-terminal identities and is atomic."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "results/research/issue438/make_formal_sid.py"


def _module():
    spec = importlib.util.spec_from_file_location("guided_export", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkpoint(tmp_path, epoch, selection):
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": {}, "epoch": epoch, "selection": selection,
                "run_id": "r", "source_tree": "s", "provenance": {}}, path)
    return path


@pytest.mark.parametrize("epoch,selection", [(999, "final_epoch"), (1000, "best"), (999, "best")])
def test_non_terminal_identity_is_rejected(tmp_path, monkeypatch, epoch, selection):
    module = _module()
    ckpt = _checkpoint(tmp_path, epoch, selection)
    monkeypatch.setattr(module, "RESULT", tmp_path)
    (tmp_path / "rqvae_best.pth").write_bytes(ckpt.read_bytes())
    formal = tmp_path / "item_sids.json"
    formal.write_text('{"keep": true}')
    with pytest.raises(SystemExit):
        module._checkpoint_identity()
    assert formal.read_text() == '{"keep": true}'


def test_missing_provenance_is_rejected(tmp_path, monkeypatch):
    module = _module()
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": {}, "epoch": 1000, "selection": "final_epoch"}, path)
    monkeypatch.setattr(module, "RESULT", tmp_path)
    (tmp_path / "rqvae_best.pth").write_bytes(path.read_bytes())
    (tmp_path / "item_sids.json").write_text('{"keep": true}')
    with pytest.raises(SystemExit):
        module._checkpoint_identity()
    assert (tmp_path / "item_sids.json").read_text() == '{"keep": true}'
