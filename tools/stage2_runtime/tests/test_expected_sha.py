import pytest
from tools.stage2_runtime import service


def test_expected_sha_mismatch_is_refused(monkeypatch):
    monkeypatch.setattr(service, "_require_git_head", lambda: "a" * 40)
    out = service.tool_stage2_start("unknown", expected_sha="b" * 40)
    assert out["started"] is False and "expected_sha" in out["refused"]


def test_dirty_worktree_is_refused(monkeypatch):
    monkeypatch.setattr(service, "_require_git_head", lambda: "a" * 40)
    monkeypatch.setattr(service.subprocess, "check_output", lambda *a, **k: " M file\n")
    out = service.tool_stage2_start("unknown", expected_sha="a" * 40)
    assert out["started"] is False and "dirty" in out["refused"]
