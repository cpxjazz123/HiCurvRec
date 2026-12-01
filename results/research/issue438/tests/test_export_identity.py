"""Issue #439/#440: the guided export identity checks and the recoverable publish."""
from __future__ import annotations

import importlib.util
import json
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


def _checkpoint(tmp_path, epoch=1000, selection="final_epoch", provenance=None, source="src"):
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": {}, "epoch": epoch, "selection": selection,
                "run_id": "r", "source_tree": str(source),
                "provenance": provenance or {}}, path)
    return path


def _fake_imports(monkeypatch, module, provenance):
    source_hashes = lambda _: provenance.get("candidate_sources", {})
    monkeypatch.setattr(module, "sha", lambda p: "config-hash" if str(p).endswith("train_config.json")
                        else __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest())
    assert source_hashes


def test_identity_rejects_non_terminal_and_bad_provenance(tmp_path, monkeypatch):
    import hashlib
    import tools.issue252.archive_audit as audit
    module = _module()
    monkeypatch.setattr(module, "RESULT", tmp_path)
    config_sha = hashlib.sha256((module.TREE / "config/train_config.json").read_bytes()).hexdigest()
    good_provenance = {"candidate_sources": {"config/train_config.json": config_sha}}
    monkeypatch.setattr(audit, "source_hashes", lambda _: {"config/train_config.json": config_sha})
    (tmp_path / "rqvae_best.pth").write_bytes(_checkpoint(tmp_path, epoch=999).read_bytes())
    with pytest.raises(SystemExit):
        module._checkpoint_identity()
    (tmp_path / "rqvae_best.pth").write_bytes(_checkpoint(tmp_path, selection="best").read_bytes())
    with pytest.raises(SystemExit):
        module._checkpoint_identity()
    (tmp_path / "rqvae_best.pth").write_bytes(_checkpoint(tmp_path, provenance=good_provenance).read_bytes())
    assert module._checkpoint_identity()["epoch"] == 1000
    (tmp_path / "rqvae_best.pth").write_bytes(_checkpoint(tmp_path, provenance={"candidate_sources": {}}).read_bytes())
    with pytest.raises(SystemExit):
        module._checkpoint_identity()


def test_publish_is_recoverable_at_every_stage(tmp_path, monkeypatch):
    module = _module()
    formal = tmp_path / "item_sids.json"
    manifest = tmp_path / "export_manifest.json"
    backup = tmp_path / "item_sids.binding_invalid.json"
    formal.write_text('{"old": 1}')
    manifest.write_text('{"old_manifest": 1}')
    new_bytes = b'{"new": 2}'
    new_manifest = {"sid_sha256": "deadbeef"}
    # The successful publish replaces both files and keeps the old SID as the backup.
    module._publish(formal, manifest, new_bytes, new_manifest, backup)
    assert formal.read_bytes() == new_bytes
    assert json.loads(manifest.read_text()) == new_manifest
    assert backup.read_text() == '{"old": 1}'
    # A failure on the SID replace leaves the previous pair untouched.
    formal.write_text('{"old": 1}')
    manifest.write_text('{"old_manifest": 1}')
    real_replace = Path.replace
    calls = {"n": 0}

    def failing_replace(self, target):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("replace failed")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(OSError):
        module._publish(formal, manifest, b'{"new": 3}', {"sid_sha256": "cafe"}, backup)
    assert formal.read_text() == '{"old": 1}'
    assert json.loads(manifest.read_text()) == {"old_manifest": 1}
    # A failure on the manifest replace restores the old SID.
    calls["n"] = 0
    formal.write_text('{"old": 1}')
    manifest.write_text('{"old_manifest": 1}')
    with pytest.raises(OSError):
        module._publish(formal, manifest, b'{"new": 4}', {"sid_sha256": "beef"}, backup)
    assert formal.read_text() == '{"old": 1}'
    assert json.loads(manifest.read_text()) == {"old_manifest": 1}
