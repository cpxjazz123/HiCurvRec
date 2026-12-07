"""Issue #883: final read-only AE entry covering issue855..882 (16 suites)."""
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
AE = REPO / "results/research/issue877/AE_VERIFY_REPORT.json"
SIGNOFF = REPO / "results/research/issue882/FINAL_SIGNOFF_V23.json"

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
    ("issue878", "results/research/issue878/test_readme_artifact.py"),
    ("issue879", "results/research/issue879/test_camera_ready.py"),
    ("issue880", "results/research/issue880/test_release_manifest.py"),
    ("issue881", "results/research/issue881/test_release_tarball.py"),
    ("issue882", "results/research/issue882/test_final_signoff.py"),
]
MUTABLE = ["results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"]


def parse_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    get = lambda key, default="0": suite.get(key, default)
    tests, failures, errors, skipped = (int(get(k)) for k in ("tests", "failures", "errors", "skipped"))
    return {"tests": tests, "failures": failures, "errors": errors, "skipped": skipped,
            "passed": tests - failures - errors - skipped, "pytest_time_s": float(get("time", "0"))}


def main() -> int:
    logs = OUT / "suite_logs"
    junit = OUT / "junit"
    logs.mkdir(exist_ok=True)
    junit.mkdir(exist_ok=True)
    snapshots = {rel: (REPO / rel).read_bytes() for rel in MUTABLE if (REPO / rel).is_file()}
    restored, rows = [], []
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
    ready = (totals["suites"] == len(SUITES) == 16 and totals["failed"] == 0
             and totals["errors"] == 0 and totals["skipped"] == 0 and totals["tests"] > 0
             and all(r["exit_code"] == 0 and r["tests"] > 0 for r in rows))
    ae = json.loads(AE.read_text())
    signoff = json.loads(SIGNOFF.read_text())
    payload = {
        "schema": "genrec.issue883.ae_verify_final/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "python": sys.version.split()[0],
        "suites": rows,
        "totals": totals,
        "upstream": {"ae_ready": bool(ae["ae_ready"]), "final_signoff_pass": bool(signoff["final_signoff_pass"])},
        "restored_after_suite": restored,
        "ae_final_ready": bool(ready),
    }
    (OUT / "AE_VERIFY_FINAL_REPORT.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# AE_VERIFY_FINAL_REPORT — issue855..882 read-only verification",
        "",
        f"Repo SHA `{payload['repo_sha']}` · Python {payload['python']} · generated {payload['generated_at']}",
        "",
        f"**AE_FINAL_READY = {'true' if ready else 'false'}** — {totals['suites']} suites, "
        f"{totals['tests']} tests, {totals['passed']} passed, {totals['failed']} failed, "
        f"{totals['errors']} errors, {totals['skipped']} skipped, {totals['wall_time_s']:.2f} s wall.",
        "",
        f"Upstream: AE_READY={str(payload['upstream']['ae_ready']).lower()}, "
        f"FINAL_SIGNOFF_PASS={str(payload['upstream']['final_signoff_pass']).lower()}.",
        "",
        "| suite | tests | passed | failed | errors | skipped | pytest s | wall s | exit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| `{r['issue']}` | {r['tests']} | {r['passed']} | {r['failures']} | {r['errors']} | "
                     f"{r['skipped']} | {r['pytest_time_s']:.3f} | {r['wall_time_s']:.3f} | {r['exit_code']} |")
    if restored:
        lines += ["", "The issue875 LaTeX test regenerates its tracked PDF; the runner restored the pre-run "
                  "bytes after that suite so issue876/880/881 remain valid: " + ", ".join(f"`{p}`" for p in restored) + "."]
    (OUT / "AE_VERIFY_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ae_final_ready": ready, "totals": totals}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
