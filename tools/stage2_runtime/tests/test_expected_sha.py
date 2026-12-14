import pytest
from tools.mcp_shared.sha_lock import ShaLockError
from tools.stage2_runtime import service


def test_missing_or_mismatched_sha_is_refused(monkeypatch):
    def refuse(repo, sha):
        raise ShaLockError("expected_sha is required for a formal launch")
    monkeypatch.setattr(service, "assert_clean_expected_sha", refuse)
    out = service.tool_stage2_start("unknown")
    assert out["started"] is False and "sha lock" in out["refused"]


def test_dirty_worktree_is_refused(monkeypatch):
    def refuse(repo, sha):
        raise ShaLockError("worktree is not clean for a locked formal run")
    monkeypatch.setattr(service, "assert_clean_expected_sha", refuse)
    out = service.tool_stage2_start("unknown", expected_sha="a" * 40)
    assert out["started"] is False and "sha lock" in out["refused"]
