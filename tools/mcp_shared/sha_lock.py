"""Fail-closed clean-worktree / expected-commit lock for formal GPU launches."""
from __future__ import annotations

import subprocess
from pathlib import Path


class ShaLockError(RuntimeError):
    """The worktree or HEAD does not match the issue's launch lock."""


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if completed.returncode:
        raise ShaLockError(completed.stderr.strip() or completed.stdout.strip() or "git failed")
    return completed.stdout.strip()


def assert_clean_expected_sha(repo: Path | str, expected_sha: str | None) -> dict:
    """Require a clean worktree and the exact HEAD commit.

    ``expected_sha`` is mandatory for every caller: a missing, empty or malformed
    value must never turn the lock off.  Diagnosis callers that only read state
    do not call this function.
    """
    if expected_sha is None or not str(expected_sha).strip():
        raise ShaLockError("expected_sha is required for a formal launch")
    expected = str(expected_sha).strip().lower()
    if len(expected) != 40 or any(c not in "0123456789abcdef" for c in expected):
        raise ShaLockError("expected_sha must be a full 40-character git SHA")
    root = Path(repo).resolve()
    status = _git(root, "status", "--porcelain", "--untracked-files=all")
    if status:
        raise ShaLockError("worktree is not clean for a locked formal run")
    head = _git(root, "rev-parse", "HEAD").lower()
    if head != expected:
        raise ShaLockError(f"HEAD {head} does not match expected_sha {expected}")
    return {"locked": True, "expected_sha": expected, "git_commit": head, "clean": True}
