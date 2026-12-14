"""Issue #1191: formal launch refuses dirty worktrees and mismatched HEAD."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mcp_shared.sha_lock import ShaLockError, assert_clean_expected_sha  # noqa: E402


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "test"], check=True)
    (tmp_path / "tracked.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "init"], check=True)
    return tmp_path, subprocess.check_output(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()


def test_matching_clean_head_passes(tmp_path):
    repo, head = _repo(tmp_path)
    result = assert_clean_expected_sha(repo, head)
    assert result["locked"] is True and result["git_commit"] == head


def test_mismatched_head_fails_closed(tmp_path):
    repo, _ = _repo(tmp_path)
    with pytest.raises(ShaLockError, match="does not match"):
        assert_clean_expected_sha(repo, "a" * 40)


def test_dirty_worktree_fails_closed(tmp_path):
    repo, head = _repo(tmp_path)
    (repo / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ShaLockError, match="not clean"):
        assert_clean_expected_sha(repo, head)


def test_bad_sha_format_fails_closed(tmp_path):
    repo, _ = _repo(tmp_path)
    with pytest.raises(ShaLockError, match="full 40"):
        assert_clean_expected_sha(repo, "abc")


def test_missing_expected_sha_fails_closed(tmp_path):
    repo, _ = _repo(tmp_path)
    with pytest.raises(ShaLockError, match="required"):
        assert_clean_expected_sha(repo, None)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_sha_fails_closed(value):
    with pytest.raises(ShaLockError, match="required"):
        assert_clean_expected_sha(Path("."), value)
