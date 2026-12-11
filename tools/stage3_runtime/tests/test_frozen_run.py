"""Issue #424: the frozen entry rejects a tampered snapshot and ignores the worktree."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools/stage3_runtime"))
import frozen_run  # noqa: E402


def _load_tampered(tmp_path, monkeypatch):
    # Materialise the real snapshot, then point the module at a tampered copy.
    frozen_run._materialise()
    copy_dir = tmp_path / "stage3_T5Train"
    copy_dir.mkdir()
    for path in frozen_run.SNAPSHOT_STAGE3.rglob("*.py"):
        rel = path.relative_to(frozen_run.SNAPSHOT_STAGE3)
        target = copy_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    trainer = copy_dir / "train_HG-Rec.py"
    trainer.write_bytes(trainer.read_bytes() + b"\n# tampered\n")
    monkeypatch.setattr(frozen_run, "SNAPSHOT_STAGE3", copy_dir)
    monkeypatch.setattr(frozen_run, "SNAPSHOT_TRAINER", trainer)
    return trainer


def test_tampered_snapshot_is_rejected(tmp_path, monkeypatch):
    trainer = _load_tampered(tmp_path, monkeypatch)
    try:
        frozen_run._materialise()
    except SystemExit as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("a tampered snapshot trainer must be rejected")
    assert trainer.read_bytes().endswith(b"# tampered\n")


def test_worktree_changes_do_not_touch_the_snapshot(tmp_path, monkeypatch):
    frozen_run._materialise()
    snapshot_sha = hashlib.sha256(frozen_run.SNAPSHOT_TRAINER.read_bytes()).hexdigest()
    # A later push rewrites the public trainer; the snapshot stays byte-identical.
    repo_trainer = REPO / "stage3_T5Train/train_HG-Rec.py"
    before = repo_trainer.read_bytes()
    try:
        repo_trainer.write_bytes(before + b"\n# public edit\n")
        frozen_run._materialise()
        assert hashlib.sha256(frozen_run.SNAPSHOT_TRAINER.read_bytes()).hexdigest() == snapshot_sha
    finally:
        repo_trainer.write_bytes(before)
    assert frozen_run.FROZEN_TRAINER_SHA256 == snapshot_sha


def test_snapshot_trainer_matches_the_frozen_commit():
    frozen_run._materialise()
    archive = frozen_run.subprocess.run(
        ["git", "-C", str(REPO), "show", frozen_run.FROZEN_COMMIT + ":stage3_T5Train/train_HG-Rec.py"],
        capture_output=True, check=True).stdout
    assert hashlib.sha256(archive).hexdigest() == frozen_run.FROZEN_TRAINER_SHA256
    assert hashlib.sha256(frozen_run.SNAPSHOT_TRAINER.read_bytes()).hexdigest() == frozen_run.FROZEN_TRAINER_SHA256
