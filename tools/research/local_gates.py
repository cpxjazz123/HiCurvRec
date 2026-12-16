"""Issue #1192: local-only commit/push gates (no cloud CI).

The hooks deliberately re-check the repository rather than trusting staged
metadata.  A gate failure is always fatal; the fix is printed for the user.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

RECEIPT_RE = re.compile(r"(results/research/issue[0-9]+)/")
CANDIDATE_RE = re.compile(r"^(stage2_RQ-VAE/(?:reproduce/)?TIGER_[^/]+)/")
HOOKS_PATH = ".githooks"
GATE_TESTS = (
    "tools/stage2_identity/tests/test_export_contract.py",
    "tools/mcp_shared/tests/test_sha_lock.py",
    "tools/research/tests/test_verify_receipts.py",
    "tools/research/tests/test_generate_receipt.py",
    "tools/research/tests/test_githooks.py",
)


class GateError(RuntimeError):
    pass


def repo_root(repo: Path | str | None = None) -> Path:
    if repo is not None:
        return Path(repo).resolve()
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, cwd=None,
    )
    if completed.returncode != 0:
        raise GateError("not inside a git worktree")
    return Path(completed.stdout.strip()).resolve()


def hooks_path(repo: Path | str | None = None) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root(repo)), "config", "--get", "core.hooksPath"],
        capture_output=True, text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def require_hooks_path(repo: Path | str | None = None) -> None:
    root = repo_root(repo)
    configured = hooks_path(root)
    if configured != HOOKS_PATH:
        raise GateError(
            "local gates are not active: run "
            f"`git -C {root} config core.hooksPath {HOOKS_PATH}` "
            "(and keep .githooks/ version-controlled)"
        )
    hook = root / HOOKS_PATH / "pre-commit"
    if not hook.is_file():
        raise GateError(f"missing version-controlled hook: {hook}")


def changed_paths(repo: Path | str, *, mode: str) -> list[str]:
    root = repo_root(repo)
    if mode == "pre-commit":
        command = ["git", "-C", str(root), "diff", "--cached", "--name-only"]
    elif mode == "pre-push":
        # A push hook is about the commits being pushed now, not every
        # historical receipt that was new relative to an old remote.  When
        # several commits are pushed, each commit's own pre-commit hook has
        # already checked its receipt directory.
        command = ["git", "-C", str(root), "diff", "--name-only", "HEAD~1...HEAD"]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            command = ["git", "-C", str(root), "diff", "--name-only", "HEAD"]
    else:
        raise GateError(f"unknown gate mode: {mode}")
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise GateError(completed.stderr.strip() or "git diff failed")
    return [line for line in completed.stdout.splitlines() if line.strip()]


def receipts_from(paths: Iterable[str]) -> list[str]:
    found = {m.group(1) for value in paths if (m := RECEIPT_RE.search(value))}
    return sorted(found)


def candidates_from(paths: Iterable[str]) -> list[str]:
    found = {m.group(1) for value in paths if (m := CANDIDATE_RE.search(value))}
    return sorted(found)


def _run(command: Sequence[str], *, cwd: Path, env: dict | None = None) -> int:
    print("+ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=str(cwd), env=env)
    return completed.returncode


def is_canonical_receipt(receipt: Path) -> bool:
    """New receipts have a file manifest; older research receipts do not."""
    module = receipt / "MODULE_CHECKS.json"
    hashes = receipt / "source_hashes.txt"
    if not module.is_file() or not hashes.is_file():
        return False
    try:
        data = json.loads(module.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and isinstance(data.get("files"), dict)


def verify_receipts(repo: Path | str, receipts: Iterable[str], *,
                    python: str | None = None) -> list[str]:
    root = repo_root(repo)
    skipped = []
    for relative in receipts:
        receipt = root / relative
        if not is_canonical_receipt(receipt):
            print(f"legacy receipt without file manifest: {relative} (not current-HEAD verifiable)")
            skipped.append(relative)
            continue
        code = _run([python or sys.executable, "tools/research/verify_receipts.py",
                     str(receipt)], cwd=root)
        if code != 0:
            raise GateError(f"receipt verification failed: {relative}")
    return skipped


def run_gate_tests(repo: Path | str, *, python: str | None = None) -> None:
    root = repo_root(repo)
    code = _run([python or sys.executable, "-m", "pytest", *GATE_TESTS, "-q"],
                cwd=root)
    if code != 0:
        raise GateError("export/sha/receipt gate tests failed")


def run_no_host_assets(repo: Path | str, candidates: Iterable[str], *,
                       python: str | None = None) -> None:
    """Run candidate tests in a copy with no host assets.

    Tests that need the real graph/checkpoint must carry a ``skipif``.  A
    missing guard therefore fails locally instead of only in a clean CI image.
    """
    root = repo_root(repo)
    candidates = list(candidates)
    if not candidates:
        return
    (root / "results" / "research").mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=".receipt-gate-", dir=root / "results" / "research"))
    try:
        for relative in candidates:
            source = root / relative
            if not source.is_dir():
                raise GateError(f"candidate tree does not exist: {relative}")
            destination = temp_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                source, destination,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
            )
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["GENREC_NO_HOST_ASSETS"] = "1"
            real_assets = (root / "assets").resolve()
            env["GENREC_HOST_ASSETS"] = str(temp_root / "absent-assets")
            if real_assets.exists():
                # Keep the variable informational; the copy simply has no
                # sibling assets directory, which is the actual condition.
                env["GENREC_REAL_ASSETS"] = str(real_assets)
            code = _run([python or sys.executable, "-m", "pytest", "tests", "-q"],
                        cwd=destination, env=env)
            if code != 0:
                raise GateError(
                    f"candidate tests need a host-asset skipif or use a missing asset: {relative}"
                )
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def run_gates(repo: Path | str, *, mode: str, python: str | None = None,
              run_tests: bool = True) -> dict:
    root = repo_root(repo)
    require_hooks_path(root)
    paths = changed_paths(root, mode=mode)
    receipts = receipts_from(paths)
    candidates = candidates_from(paths)
    skipped = verify_receipts(root, receipts, python=python)
    if run_tests:
        run_gate_tests(root, python=python)
        run_no_host_assets(root, candidates, python=python)
    return {"receipts": receipts, "skipped_receipts": skipped,
            "candidates": candidates, "paths": paths}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pre-commit", "pre-push"))
    parser.add_argument("--python", default=None)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_gates(".", mode=args.mode, python=args.python,
                           run_tests=not args.skip_tests)
    except (GateError, OSError) as exc:
        print(f"LOCAL GATE FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"local gates: ok ({len(result['receipts'])} receipts, "
          f"{len(result['skipped_receipts'])} legacy receipts skipped, "
          f"{len(result['candidates'])} candidate trees)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
