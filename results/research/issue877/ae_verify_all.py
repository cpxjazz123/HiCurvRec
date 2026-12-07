"""Issue #877: one-command read-only Artifact Evaluation verification."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CHECKLIST = REPO / "results/research/issue876/ARTIFACT_CHECKLIST_V23.json"

# issue875's compile test regenerates this tracked PDF with a fresh pdfTeX timestamp/ID; the
# verifier snapshots it and restores the exact bytes after that suite so issue876's SHA-256
# checklist stays valid and repeated AE runs are idempotent.
MUTABLE = ["results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"]

SUITES = [
    ("issue855", "results/research/issue855/test_verify_v23.py"),
    ("issue857", "results/research/issue857/test_package.py"),
    ("issue858", "results/research/issue858/test_latex.py"),
    ("issue863", "results/research/issue863/test_complete_refutations.py"),
    ("issue865", "results/research/issue865/test_overhead.py"),
    ("issue868", "results/research/issue868/test_reference_provenance.py"),
    ("issue869", "results/research/issue869/test_baseline_comparison.py"),
    ("issue872", "results/research/issue872/test_plot_data.py"),
    ("issue873", "results/research/issue873/test_figures.py"),
    ("issue875", "results/research/issue875/test_paper_with_figures.py"),
    ("issue876", "results/research/issue876/test_artifact_checklist.py"),
]


def parse_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    get = lambda key, default="0": suite.get(key, default)
    tests = int(get("tests"))
    failures = int(get("failures"))
    errors = int(get("errors"))
    skipped = int(get("skipped"))
    return {"tests": tests, "failures": failures, "errors": errors, "skipped": skipped,
            "passed": tests - failures - errors - skipped, "pytest_time_s": float(get("time", "0"))}


def main() -> int:
    logs = OUT / "suite_logs"
    junit = OUT / "junit"
    logs.mkdir(exist_ok=True)
    junit.mkdir(exist_ok=True)
    snapshots = {rel: (REPO / rel).read_bytes() for rel in MUTABLE if (REPO / rel).is_file()}
    restored = []
    rows = []
    for issue, test in SUITES:
        log_path = logs / f"{issue}.txt"
        junit_path = junit / f"{issue}.xml"
        if junit_path.exists():
            junit_path.unlink()
        cmd = [sys.executable, "-m", "pytest", "-q", "--junitxml", str(junit_path), test]
        start = time.monotonic()
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write("# cwd=" + str(REPO) + "\n# cmd=" + " ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, timeout=600)
        wall = time.monotonic() - start
        stats = parse_junit(junit_path) if junit_path.exists() else {
            "tests": 0, "failures": 0, "errors": 1, "skipped": 0, "passed": 0, "pytest_time_s": 0.0}
        rows.append({"issue": issue, "test": test, "exit_code": proc.returncode,
                     "log": str(log_path.relative_to(REPO)),
                     "junit": str(junit_path.relative_to(REPO)),
                     "wall_time_s": round(wall, 3), **stats})
        if issue == "issue875":
            for rel, data in snapshots.items():
                path = REPO / rel
                if (not path.is_file()) or path.read_bytes() != data:
                    path.write_bytes(data)
                    restored.append(rel)

    totals = {
        "suites": len(rows),
        "tests": sum(r["tests"] for r in rows),
        "passed": sum(r["passed"] for r in rows),
        "failed": sum(r["failures"] for r in rows),
        "errors": sum(r["errors"] for r in rows),
        "skipped": sum(r["skipped"] for r in rows),
        "wall_time_s": round(sum(r["wall_time_s"] for r in rows), 3),
    }
    ae_ready = (totals["suites"] == len(SUITES) and totals["failed"] == 0 and totals["errors"] == 0
                and totals["skipped"] == 0 and totals["tests"] > 0
                and all(r["exit_code"] == 0 and r["tests"] > 0 for r in rows))
    checklist = json.loads(CHECKLIST.read_text())
    payload = {
        "schema": "genrec.issue877.ae_verify/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "python": sys.version.split()[0],
        "suites": rows,
        "totals": totals,
        "artifact_checklist": {"path": str(CHECKLIST.relative_to(REPO)),
                               "files": checklist["totals"]["files"],
                               "bytes": checklist["totals"]["bytes"]},
        "restored_after_suite": restored,
        "ae_ready": bool(ae_ready),
    }
    (OUT / "AE_VERIFY_REPORT.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# AE_VERIFY_REPORT — one-command Artifact Evaluation verification",
        "",
        f"Repo SHA `{payload['repo_sha']}` · Python {payload['python']} · "
        f"generated {payload['generated_at']}",
        "",
        f"**AE_READY = {'true' if ae_ready else 'false'}** — {totals['suites']} suites, "
        f"{totals['tests']} tests, {totals['passed']} passed, {totals['failed']} failed, "
        f"{totals['errors']} errors, {totals['skipped']} skipped, "
        f"{totals['wall_time_s']:.2f} s wall.",
        "",
        "| suite | tests | passed | failed | errors | skipped | pytest s | wall s | exit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| `{r['issue']}` | {r['tests']} | {r['passed']} | {r['failures']} | "
                     f"{r['errors']} | {r['skipped']} | {r['pytest_time_s']:.3f} | "
                     f"{r['wall_time_s']:.3f} | {r['exit_code']} |")
    lines += ["", "## SHA-256 manifest", "",
              f"`issue876` re-verifies the {checklist['totals']['files']:,}-file / "
              f"{checklist['totals']['bytes']:,}-byte ARTIFACT_CHECKLIST_V23 (path, bytes and SHA-256 of "
              "every entry).", "",
              "Logs: `suite_logs/<issue>.txt`; JUnit: `junit/<issue>.xml`."]
    if restored:
        lines += ["", "Note: " + ", ".join(f"`{r}`" for r in restored) + " was regenerated by the "
                  "issue875 LaTeX test and restored byte-for-byte from the pre-run snapshot so the "
                  "issue876 SHA-256 checklist remains valid and the AE command is idempotent."]
    (OUT / "AE_VERIFY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ae_ready": ae_ready, "totals": totals}, indent=2))
    return 0 if ae_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
