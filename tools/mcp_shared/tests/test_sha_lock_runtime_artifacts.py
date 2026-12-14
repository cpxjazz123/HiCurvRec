"""Issue #1194: ignored Stage2/Stage3 runtime artifacts must not deadlock Stage3.

The lock is checked against a temporary clean repository so this test proves the
versioned ``.gitignore`` contract itself, not a local ``.git/info/exclude`` entry.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
from tools.mcp_shared.sha_lock import ShaLockError, assert_clean_expected_sha  # noqa: E402
from tools.stage3_runtime import service as stage3_service  # noqa: E402


def _git_repo(tmp_path: Path) -> tuple[Path, str]:
    shutil.copy2(REPO / ".gitignore", tmp_path / ".gitignore")
    (tmp_path / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", ".gitignore", "tracked.py"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "base"], check=True)
    head = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()
    return tmp_path, head


def test_stage2_runs_and_stage3_logs_are_ignored(tmp_path):
    repo, head = _git_repo(tmp_path)
    run = repo / "results/stage2_RQ-VAE/_runs/stage2_demo/TIGER_demo_rq/result"
    run.mkdir(parents=True)
    (run / "workspace.json").write_text("{}\n", encoding="utf-8")
    stage3 = repo / "results/stage3_T5Train/TIGER_demo_rq/logs/run"
    stage3.mkdir(parents=True)
    (stage3 / "HG_Rec.log").write_text("log\n", encoding="utf-8")
    assert assert_clean_expected_sha(repo, head)["locked"] is True


def test_stage3_entry_gets_past_sha_lock_with_runtime_artifacts(tmp_path, monkeypatch):
    repo, head = _git_repo(tmp_path)
    (repo / "results/stage2_RQ-VAE/_runs/demo").mkdir(parents=True)
    monkeypatch.setattr(stage3_service, "REPO", repo)
    result = stage3_service.tool_stage3_start(None, expected_sha=head)
    assert result["started"] is False
    assert "item_sids is required" in result["refused"], result


def test_non_whitelisted_untracked_file_still_fails_closed(tmp_path):
    repo, head = _git_repo(tmp_path)
    (repo / "new_source.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ShaLockError, match="not clean"):
        assert_clean_expected_sha(repo, head)
