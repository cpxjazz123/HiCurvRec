"""Issue #439/#440/#441/#442: export identity checks and the recoverable publish."""
from __future__ import annotations

import hashlib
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


def _write_checkpoint(path: Path, *, epoch=1000, selection="final_epoch", run_id="r",
                      provenance=None, source="src") -> None:
    torch.save({"state_dict": {}, "epoch": epoch, "selection": selection,
                "run_id": run_id, "source_tree": source, "provenance": provenance or {}}, path)


def _good_provenance(module):
    config_sha = hashlib.sha256((module.TREE / "config/train_config.json").read_bytes()).hexdigest()
    return {"candidate_sources": {
        "config/train_config.json": config_sha,
        "train_rqvae.py": hashlib.sha256((module.TREE / "train_rqvae.py").read_bytes()).hexdigest(),
        "model/model.py": hashlib.sha256((module.TREE / "model/model.py").read_bytes()).hexdigest(),
        "model/layers.py": hashlib.sha256((module.TREE / "model/layers.py").read_bytes()).hexdigest(),
    }}


@pytest.fixture()
def identity_env(tmp_path, monkeypatch):
    import tools.issue252.archive_audit as audit
    module = _module()
    monkeypatch.setattr(module, "RESULT", tmp_path)
    provenance = _good_provenance(module)
    monkeypatch.setattr(audit, "source_hashes", lambda _: provenance["candidate_sources"])
    return module, tmp_path, provenance


@pytest.mark.parametrize("case,reason", [
    ("epoch", "epoch"),
    ("selection", "selection"),
    ("run_id", "run_id"),
    ("source", "source hashes"),
])
def test_identity_rejections_hit_their_own_check(identity_env, case, reason):
    module, tmp_path, provenance = identity_env
    target = tmp_path / f"ckpt_{case}.pth"
    kwargs = {"run_id": module.RUN, "provenance": provenance}
    if case == "epoch":
        kwargs["epoch"] = 999
    elif case == "selection":
        kwargs["selection"] = "best"
    elif case == "run_id":
        kwargs["run_id"] = "other"
    elif case == "source":
        bad = json.loads(json.dumps(provenance))
        bad["candidate_sources"]["model/model.py"] = "0" * 64
        kwargs["provenance"] = bad
    _write_checkpoint(target, **kwargs)
    (tmp_path / "rqvae_best.pth").write_bytes(target.read_bytes())
    with pytest.raises(SystemExit, match=reason):
        module._checkpoint_identity()


def test_identity_accepts_the_registered_identity(identity_env):
    module, tmp_path, provenance = identity_env
    target = tmp_path / "ckpt_good.pth"
    _write_checkpoint(target, run_id=module.RUN, provenance=provenance)
    (tmp_path / "rqvae_best.pth").write_bytes(target.read_bytes())
    assert module._checkpoint_identity()["epoch"] == 1000


def test_main_serialization_and_publish_contract(tmp_path, monkeypatch):
    # Run the actual serialization + publish path with a small stand-in payload while
    # the disk SID and manifest are different files.
    module = _module()
    formal = tmp_path / "item_sids.json"
    manifest = tmp_path / "export_manifest.json"
    backup = tmp_path / "item_sids.binding_invalid.json"
    formal.write_text('{"0": [1, 2, 3, 0]}')
    manifest.write_text('{"old_manifest": 1}')
    payload = {str(i): [i, i + 1, i + 2, 0] for i in range(4)}
    sid_bytes = json.dumps(payload).encode("utf-8")
    manifest_json = {"sid_sha256": hashlib.sha256(sid_bytes).hexdigest()}
    module._publish(formal, manifest_path := manifest, sid_bytes, manifest_json, backup)
    assert hashlib.sha256(formal.read_bytes()).hexdigest() == manifest_json["sid_sha256"]
    assert json.loads(formal.read_text()) == payload
    assert json.loads(manifest.read_text())["sid_sha256"] == manifest_json["sid_sha256"]
    assert json.loads(backup.read_text()) == {"0": [1, 2, 3, 0]}


@pytest.mark.parametrize("fail_at", [1, 2])
def test_replace_failures_restore_the_old_pair(tmp_path, monkeypatch, fail_at):
    module = _module()
    formal = tmp_path / "item_sids.json"
    manifest = tmp_path / "export_manifest.json"
    backup = tmp_path / "item_sids.binding_invalid.json"
    formal.write_text('{"old": 1}')
    manifest.write_text('{"old_manifest": 1}')
    real_replace = Path.replace
    calls = {"n": 0}

    def failing_replace(self, target):
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise OSError("replace failed")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(OSError):
        module._publish(formal, manifest, b'{"new": 3}', {"sid_sha256": "cafe"}, backup)
    assert calls["n"] >= fail_at
    assert formal.read_text() == '{"old": 1}'
    assert json.loads(manifest.read_text()) == {"old_manifest": 1}


def test_first_export_without_old_file(tmp_path, monkeypatch):
    module = _module()
    formal = tmp_path / "item_sids.json"
    manifest = tmp_path / "export_manifest.json"
    backup = tmp_path / "item_sids.binding_invalid.json"
    new_bytes = b'{"fresh": 9}'
    module._publish(formal, manifest, new_bytes, {"sid_sha256": hashlib.sha256(new_bytes).hexdigest()}, backup)
    assert formal.read_bytes() == new_bytes
    assert not backup.exists()


def test_temp_write_failure_leaves_the_old_pair(tmp_path, monkeypatch):
    module = _module()
    formal = tmp_path / "item_sids.json"
    manifest = tmp_path / "export_manifest.json"
    backup = tmp_path / "item_sids.binding_invalid.json"
    formal.write_text('{"old": 1}')
    manifest.write_text('{"old_manifest": 1}')
    real_write = Path.write_bytes

    def failing_write(self, data):
        if self.suffix == ".partial":
            raise OSError("disk full")
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", failing_write)
    with pytest.raises(OSError):
        module._publish(formal, manifest, b'{"new": 5}', {"sid_sha256": "x"}, backup)
    assert formal.read_text() == '{"old": 1}'
    assert json.loads(manifest.read_text()) == {"old_manifest": 1}
