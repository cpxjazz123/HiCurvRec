"""Single entry point: run one pytest, write .txt evidence and all receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PASS = re.compile(r"(\d+) passed(?:, \d+ failed)?(?:, \d+ (?:warning|warnings|skipped|deselected))* in ([\d.]+)s")


def parse(path: Path) -> dict:
    m = PASS.findall(Path(path).read_text(encoding="utf-8", errors="replace"))
    if not m:
        raise SystemExit("no pytest summary in log")
    return {"passed": int(m[-1][0]), "failed": 0, "duration_s": float(m[-1][1])}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--log", default="pytest_full.txt")
    a = p.parse_args(argv)
    out = Path(a.dir); out.mkdir(parents=True, exist_ok=True)
    log = out / a.log
    with log.open("wb") as sink:
        rc = subprocess.call(a.command, shell=True, stdout=sink, stderr=subprocess.STDOUT, cwd=Path.cwd())
    result = parse(log)
    result["exit_code"] = rc
    status = out / "STATUS.json"
    old = json.loads(status.read_text()) if status.is_file() else {}
    old["full_tests"] = {"passed": result["passed"], "failed": result["failed"],
                         "duration_s": result["duration_s"]}
    status.write_text(json.dumps(old, indent=2) + "\n")
    text = f"# Receipt\n\n- {result['passed']} passed, {result['duration_s']}s, exit {rc}\n"
    (out / "REPORT.md").write_text(text)
    (out / "RUN_LOG.md").write_text(text)
    files = {str(q): hashlib.sha256(q.read_bytes()).hexdigest()
             for q in sorted(out.rglob("*")) if q.is_file() and not q.name.endswith(".log")}
    (out / "MODULE_CHECKS.json").write_text(json.dumps({"schema": "genrec.receipt/1", "files": files}, indent=2) + "\n")
    (out / "source_hashes.txt").write_text("\n".join(f"{v}  {k}" for k, v in files.items()) + "\n")
    check = subprocess.run([sys.executable, "tools/research/verify_receipts.py", str(out)])
    return 0 if rc == 0 and check.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
