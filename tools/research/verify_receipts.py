"""Issue #1191: fail-closed receipt and test-log verifier.

Usage:
    python tools/research/verify_receipts.py results/research/issue1187 [...]
    python tools/research/verify_receipts.py --generate --command '<pytest ...>' DIR

The verifier treats MODULE_CHECKS.json as the path/SHA manifest and
source_hashes.txt as the second hash manifest.  Every listed path must be
tracked by git, exist, match both hashes, and no `.log` path is allowed.
Pytest evidence is `.txt` only; all full logs must agree byte-for-byte and
STATUS/REPORT/RUN_LOG must agree with the canonical log's counts/duration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PASS_RE = re.compile(
    r"(?P<passed>\d+) passed"
    r"(?:, (?P<failed>\d+) failed)?"
    r"(?:, \d+ (?:warning|warnings|error|errors|skipped))?"
    r" in (?P<duration>\d+(?:\.\d+)?)s"
)


class ReceiptError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_test_log(path: Path) -> dict:
    matches = list(PASS_RE.finditer(Path(path).read_text(encoding="utf-8", errors="replace")))
    if not matches:
        raise ReceiptError(f"no pytest summary in {path}")
    match = matches[-1]
    return {"passed": int(match.group("passed")),
            "failed": int(match.group("failed") or 0),
            "duration_s": float(match.group("duration")),
            "raw": match.group(0)}


def _git_tracked(repo: Path, relative: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--error-unmatch", "--", relative],
        capture_output=True, text=True).returncode == 0


def _read_hashes(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ReceiptError(f"bad hash line in {path}: {line!r}")
        out[parts[1].strip()] = parts[0].strip()
    return out


def _paths(receipt: Path) -> set[str]:
    module = json.loads((receipt / "MODULE_CHECKS.json").read_text(encoding="utf-8"))
    if not isinstance(module, dict) or not isinstance(module.get("files"), dict):
        raise ReceiptError("MODULE_CHECKS.json has no files mapping")
    hashes = _read_hashes(receipt / "source_hashes.txt")
    return set(module["files"]) | set(hashes)


def _verify_paths(repo: Path, receipt: Path) -> int:
    module = json.loads((receipt / "MODULE_CHECKS.json").read_text(encoding="utf-8"))["files"]
    source = _read_hashes(receipt / "source_hashes.txt")
    paths = _paths(receipt)
    for rel in paths:
        if rel.endswith(".log"):
            raise ReceiptError(f"phantom .log path: {rel}")
        candidate = Path(rel)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ReceiptError(f"unsafe receipt path: {rel}")
        if not _git_tracked(repo, rel):
            raise ReceiptError(f"receipt path is not tracked by git: {rel}")
        full = repo / rel
        if not full.is_file():
            raise ReceiptError(f"receipt path is missing: {rel}")
        digest = _sha(full)
        if rel in module and module[rel] != digest:
            raise ReceiptError(f"MODULE_CHECKS hash mismatch: {rel}")
        if rel in source and source[rel] != digest:
            raise ReceiptError(f"source_hashes hash mismatch: {rel}")
        if rel in module and rel in source and module[rel] != source[rel]:
            raise ReceiptError(f"two manifests disagree: {rel}")
    return len(paths)


def _verify_logs(receipt: Path) -> dict:
    logs = sorted(p for p in receipt.glob("*.txt") if p.name.startswith("pytest"))
    if not logs:
        return {"logs": 0, "full": None}
    full = [p for p in logs if "_full" in p.name or p.name == "pytest_full.txt"]
    parsed = {p.name: parse_test_log(p) for p in logs}
    if full:
        digests = {_sha(p) for p in full}
        if len(digests) != 1:
            raise ReceiptError("full pytest logs disagree byte-for-byte")
        canonical = parsed[full[0].name]
        for p in full:
            if parsed[p.name] != canonical:
                raise ReceiptError("full pytest logs disagree on counts/duration")
    else:
        canonical = parsed[logs[0].name]
    status_path = receipt / "STATUS.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        full_field = status.get("full_tests")
        if canonical and full_field:
            for key in ("passed", "failed", "duration_s"):
                if key in full_field and float(full_field[key]) != float(canonical[key]):
                    raise ReceiptError(f"STATUS.json full_tests.{key} disagrees with log")
        focused = status.get("focused_tests")
        if focused:
            candidates = [v for v in parsed.values() if v is not canonical]
            if candidates and not any(
                    float(focused.get("passed", -1)) == v["passed"]
                    and float(focused.get("duration_s", -1)) == v["duration_s"]
                    for v in candidates):
                raise ReceiptError("STATUS.json focused_tests disagrees with focused logs")
    if canonical:
        needle_passed = f"{canonical['passed']} passed"
        needle_time = f"{canonical['duration_s']:.2f}s"
        for name in ("REPORT.md", "RUN_LOG.md"):
            path = receipt / name
            if path.is_file():
                text = path.read_text(encoding="utf-8", errors="replace")
                if needle_passed not in text or needle_time not in text:
                    raise ReceiptError(f"{name} does not state {needle_passed} / {needle_time}")
    return {"logs": len(logs), "full": canonical}


def verify_receipts(receipt: Path, repo: Path | str | None = None) -> dict:
    receipt = Path(receipt).resolve()
    repo = Path(repo).resolve() if repo is not None else receipt.parents[2]
    if not receipt.is_dir():
        raise ReceiptError(f"not a receipt directory: {receipt}")
    count = _verify_paths(repo, receipt)
    logs = _verify_logs(receipt)
    return {"receipt": str(receipt), "paths": count, **logs,
            "passed": True}


def generate_receipt(receipt: Path, command: str, *, repo: Path | str | None = None) -> dict:
    """Run one canonical pytest command and write only pytest_full.txt."""
    receipt = Path(receipt).resolve()
    repo = Path(repo).resolve() if repo is not None else receipt.parents[2]
    receipt.mkdir(parents=True, exist_ok=True)
    log = receipt / "pytest_full.txt"
    completed = subprocess.run(command, cwd=str(repo), shell=True,
                               capture_output=True, text=True)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    parsed = parse_test_log(log)
    status_path = receipt / "STATUS.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    else:
        status = {}
    status["full_tests"] = {"passed": parsed["passed"], "failed": parsed["failed"],
                            "duration_s": parsed["duration_s"]}
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    # The canonical generator updates the two manifests and stages only the
    # generated receipt files, so the tracking check remains meaningful.
    paths = [path for path in sorted(receipt.iterdir()) if path.is_file()]
    module_path = receipt / "MODULE_CHECKS.json"
    source_path = receipt / "source_hashes.txt"
    manifest_paths = {module_path, source_path}
    payload_paths = [path for path in paths if path not in manifest_paths]
    if module_path.is_file():
        module = json.loads(module_path.read_text(encoding="utf-8"))
        files = module.setdefault("files", {})
        for path in payload_paths:
            files[str(path.relative_to(repo))] = _sha(path)
        module_path.write_text(json.dumps(module, indent=2) + "\n", encoding="utf-8")
    if source_path.is_file() or module_path.is_file():
        hashes = {str(path.relative_to(repo)): _sha(path) for path in payload_paths}
        source_path.write_text("".join(f"{digest}  {rel}\n" for rel, digest in sorted(hashes.items())),
                               encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "--", str(receipt)], check=True)
    return verify_receipts(receipt, repo)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+")
    parser.add_argument("--repo", default=None)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--command", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        results = []
        for value in args.receipts:
            receipt = Path(value)
            if args.generate:
                if not args.command:
                    raise ReceiptError("--generate requires --command")
                results.append(generate_receipt(receipt, args.command, repo=args.repo))
            else:
                results.append(verify_receipts(receipt, repo=args.repo))
    except (OSError, ValueError, KeyError, ReceiptError) as exc:
        print(f"receipt verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(results, indent=2) if args.json else
          "\n".join(f"OK {item['receipt']} paths={item['paths']} logs={item['logs']}" for item in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
