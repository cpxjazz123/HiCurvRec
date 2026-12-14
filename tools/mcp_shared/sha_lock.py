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
    """Require a clean worktree and, when supplied, the exact HEAD commit.

    ``expected_sha`` is optional for diagnosis-only callers, but a formal run
    should pass it.  A dirty worktree is always refused when the lock is active.
    """
    if not expected_sha:
        return {"locked": False, "expected_sha": None}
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
