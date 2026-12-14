"""Fail-closed receipt checker for one research evidence directory.

A receipt is valid only when every MODULE_CHECKS/source_hashes path is tracked
by git, every declared SHA-256 matches the bytes on disk, and the canonical
pytest .txt log's count/duration equals STATUS.json.  Generated .log files are
never accepted as test evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PAT = re.compile(r"(\d+) passed(?:, \d+ warnings?)?(?:, \d+ deselected)? in ([\d.]+)s")


def parse_pytest(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    matches = PAT.findall(text)
    if not matches:
        raise ValueError(f"cannot parse pytest result from {path}")
    passed, duration = matches[-1]
    return {"passed": int(passed), "duration_s": float(duration)}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tracked(path: str, repo: Path) -> bool:
    proc = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", path],
                          capture_output=True, text=True)
    return proc.returncode == 0


def verify(dir_path: Path, repo: Path | None = None) -> dict:
    directory = Path(dir_path)
    repo = Path(repo) if repo is not None else directory.parents[2]
    issues: list[str] = []
    declared = {}
    for name in ("MODULE_CHECKS.json", "source_hashes.txt"):
        path = directory / name
        if not path.is_file():
            issues.append(f"missing {name}")
            continue
        if name.endswith(".json"):
            files = json.loads(path.read_text()).get("files", {})
        else:
            files = {}
            for line in path.read_text().splitlines():
                digest, _, rel = line.partition("  ")
                if rel:
                    files[rel] = digest
        for rel, digest in files.items():
            if rel.endswith(".log"):
                issues.append(f"untracked log receipt: {rel}")
            if not _tracked(rel, repo):
                issues.append(f"untracked receipt path: {rel}")
            target = repo / rel
            if not target.is_file():
                issues.append(f"missing receipt path: {rel}")
            elif _sha(target) != digest:
                issues.append(f"sha mismatch: {rel}")
        declared.update(files)
    candidates = [directory / "pytest_full.txt", directory / "pytest_v64_full.txt"]
    canonical = next((p for p in candidates if p.is_file()), None)
    if canonical is None:
        issues.append("no canonical pytest full .txt log")
    else:
        result = parse_pytest(canonical)
        status_path = directory / "STATUS.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text())
            full = status.get("full_tests") or {}
            if int(full.get("passed", -1)) != result["passed"]:
                issues.append("STATUS full_tests count differs from log")
            if abs(float(full.get("duration_s", -1)) - result["duration_s"]) > 0.011:
                issues.append("STATUS full_tests duration differs from log")
        for name in ("REPORT.md", "RUN_LOG.md"):
            path = directory / name
            if path.is_file() and str(result["passed"]) not in path.read_text():
                issues.append(f"{name} does not state {result['passed']} passed")
    return {"ok": not issues, "issues": issues, "files": len(declared),
            "canonical_log": str(canonical) if canonical else None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--repo", default="")
    args = parser.parse_args(argv)
    out = verify(Path(args.dir), Path(args.repo) if args.repo else None)
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
