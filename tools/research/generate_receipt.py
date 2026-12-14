"""Single-entry receipt generator for issue #1192.

The script is the only supported way to create a receipt: one pytest run,
one canonical ``pytest_full.txt``, then every numeric field and manifest is
derived from that log.  No hand-written counts, durations or hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PASS = re.compile(
    r"(?P<passed>\d+) passed"
    r"(?:, (?P<failed>\d+) failed)?"
    r"(?:, \d+ (?:warning|warnings|error|errors|skipped))?"
    r" in (?P<duration>\d+(?:\.\d+)?)s"
)


class ReceiptGenerationError(RuntimeError):
    pass


def parse(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    matches = list(PASS.finditer(text))
    if not matches:
        raise ReceiptGenerationError(f"no pytest summary in {path}")
    match = matches[-1]
    return {"passed": int(match.group("passed")),
            "failed": int(match.group("failed") or 0),
            "duration_s": float(match.group("duration"))}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_status(receipt: Path, parsed: dict) -> None:
    status_path = receipt / "STATUS.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    else:
        status = {}
    status["full_tests"] = {
        "passed": parsed["passed"],
        "failed": parsed["failed"],
        "duration_s": parsed["duration_s"],
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def _write_narrative(receipt: Path, parsed: dict, exit_code: int) -> None:
    text = (
        "# Receipt\n\n"
        f"- {parsed['passed']} passed in {parsed['duration_s']:.2f}s\n"
        f"- exit code: {exit_code}\n"
    )
    for name in ("REPORT.md", "RUN_LOG.md"):
        (receipt / name).write_text(text, encoding="utf-8")


def _write_manifests(receipt: Path, repo: Path, sources: tuple[str, ...] = ()) -> None:
    module_path = receipt / "MODULE_CHECKS.json"
    source_path = receipt / "source_hashes.txt"
    payload = [path for path in sorted(receipt.iterdir())
               if path.is_file() and path.name not in {"MODULE_CHECKS.json", "source_hashes.txt"}
               and not path.name.endswith(".log")]
    files = {str(path.relative_to(repo)): _sha(path) for path in payload}
    for relative in sources:
        full = (repo / relative).resolve()
        if not full.is_file():
            raise ReceiptGenerationError(f"missing source path: {relative}")
        files[relative] = _sha(full)
    module_path.write_text(json.dumps({"schema": "genrec.receipt/1", "files": files},
                                      indent=2) + "\n", encoding="utf-8")
    source_path.write_text("".join(f"{digest}  {rel}\n"
                                    for rel, digest in sorted(files.items())),
                           encoding="utf-8")


def generate(receipt: Path | str, command: str, *, repo: Path | str | None = None,
             stage: bool = True, sources: tuple[str, ...] = ()) -> dict:
    """Run ``command`` once and derive every receipt artifact from its log."""
    receipt = Path(receipt).resolve()
    root = Path(repo).resolve() if repo is not None else Path.cwd().resolve()
    receipt.mkdir(parents=True, exist_ok=True)
    log = receipt / "pytest_full.txt"
    completed = subprocess.run(command, cwd=str(root), shell=True,
                               capture_output=True, text=True)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    parsed = parse(log)
    _write_status(receipt, parsed)
    _write_narrative(receipt, parsed, completed.returncode)
    _write_manifests(receipt, root, sources)
    if stage:
        subprocess.run(["git", "-C", str(root), "add", "--", str(receipt), *sources], check=True)
    # Import only after the artifacts exist; verify_receipts imports this
    # module lazily, so there is no import-time cycle.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.research.verify_receipts import verify_receipts
    result = verify_receipts(receipt, root)
    if completed.returncode != 0:
        raise ReceiptGenerationError(
            f"pytest command failed with exit {completed.returncode}; see {log}"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--no-stage", action="store_true")
    parser.add_argument("--source", action="append", default=[],
                        help="additional tracked source path to hash in the receipt")
    args = parser.parse_args(argv)
    try:
        result = generate(args.dir, args.command, repo=args.repo,
                          stage=not args.no_stage, sources=tuple(args.source))
    except (OSError, ValueError, KeyError, ReceiptGenerationError) as exc:
        print(f"receipt generation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
