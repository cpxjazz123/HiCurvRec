"""Issue #886: 19-suite final read-only closure with byte-level invariants."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
TARBALL_JSON = REPO / "results/research/issue885/RELEASE_TARBALL_CHECK_FINAL.json"
PDF = REPO / "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"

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
    ("issue883", "results/research/issue883/test_ae_verify_final.py"),
    ("issue884", "results/research/issue884/test_final_release_index.py"),
    ("issue885", "results/research/issue885/test_release_tarball_final.py"),
]
MUTABLE = [str(PDF.relative_to(REPO))]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    get = lambda key, default="0": suite.get(key, default)
    tests, failures, errors, skipped = (int(get(k)) for k in ("tests", "failures", "errors", "skipped"))
    return {"tests": tests, "failures": failures, "errors": errors, "skipped": skipped,
            "passed": tests - failures - errors - skipped, "pytest_time_s": float(get("time", "0"))}


def load_archive_builder():
    path = REPO / "results/research/issue885/verify_release_tarball_final.py"
    spec = importlib.util.spec_from_file_location("verify_release_tarball_final", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def release_snapshot(manifest: dict) -> tuple[dict[str, str], str]:
    hashes = {e["path"]: sha256_bytes((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    lines = "".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes))
    return hashes, sha256_bytes(lines.encode("utf-8"))


def invariants(manifest: dict, archive_mod, hashes: dict[str, str], digest: str) -> dict:
    archive_sha = sha256_bytes(archive_mod.build_archive(manifest))
    return {"pdf_sha256": sha256_bytes(PDF.read_bytes()),
            "manifest_file_sha256": sha256_bytes(MANIFEST.read_bytes()),
            "final_release_tree_digest": digest,
            "release_files": len(hashes),
            "archive_sha256": archive_sha}


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    archive_mod = load_archive_builder()
    before_hashes, before_digest = release_snapshot(manifest)
    before = invariants(manifest, archive_mod, before_hashes, before_digest)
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
            proc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, timeout=900)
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
    after_hashes, after_digest = release_snapshot(manifest)
    after = invariants(manifest, archive_mod, after_hashes, after_digest)
    changed = sorted(p for p in set(before_hashes) | set(after_hashes)
                     if before_hashes.get(p) != after_hashes.get(p))
    totals = {
        "suites": len(rows),
        "tests": sum(r["tests"] for r in rows),
        "passed": sum(r["passed"] for r in rows),
        "failed": sum(r["failures"] for r in rows),
        "errors": sum(r["errors"] for r in rows),
        "skipped": sum(r["skipped"] for r in rows),
        "wall_time_s": round(sum(r["wall_time_s"] for r in rows), 3),
    }
    unchanged = (before["pdf_sha256"] == after["pdf_sha256"] == PDF_SHA
                 and before["manifest_file_sha256"] == after["manifest_file_sha256"]
                 and before["final_release_tree_digest"] == after["final_release_tree_digest"] == TREE_DIGEST
                 and before["archive_sha256"] == after["archive_sha256"] == ARCHIVE_SHA
                 and before["release_files"] == after["release_files"] == 422
                 and changed == [])
    green = (totals["suites"] == len(SUITES) == 19 and totals["tests"] == totals["passed"] == 75
             and totals["failed"] == totals["errors"] == totals["skipped"] == 0
             and all(r["exit_code"] == 0 and r["tests"] > 0 for r in rows))
    final = green and unchanged
    payload = {
        "schema": "genrec.issue886.final_closure/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "python": sys.version.split()[0],
        "suites": rows,
        "totals": totals,
        "invariants": {"before": before, "after": after, "unchanged": unchanged,
                       "changed_paths": changed,
                       "restored_after_suite": restored},
        "final_closure_pass": bool(final),
    }
    (OUT / "FINAL_CLOSURE_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# FINAL_CLOSURE_V23 — issue855..885 read-only closure",
        "",
        f"Repo SHA `{payload['repo_sha']}` · Python {payload['python']} · generated {payload['generated_at']}",
        "",
        f"## FINAL_CLOSURE_PASS = {'true' if final else 'false'}",
        "",
        f"{totals['suites']} suites · {totals['tests']} tests · {totals['passed']} passed · "
        f"{totals['failed']} failed · {totals['errors']} errors · {totals['skipped']} skipped · "
        f"{totals['wall_time_s']:.2f} s wall.",
        "",
        "| suite | tests | passed | failed | errors | skipped | pytest s | wall s | exit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| `{r['issue']}` | {r['tests']} | {r['passed']} | {r['failures']} | {r['errors']} | "
                     f"{r['skipped']} | {r['pytest_time_s']:.3f} | {r['wall_time_s']:.3f} | {r['exit_code']} |")
    lines += ["", "## Byte-level invariants (before == after)", "",
              "| quantity | value |", "|---|---|",
              f"| PDF SHA-256 | `{before['pdf_sha256']}` |",
              f"| #884 manifest file SHA-256 | `{before['manifest_file_sha256']}` |",
              f"| #884 final_release_tree_digest | `{before['final_release_tree_digest']}` |",
              f"| release files | {before['release_files']} |",
              f"| #885 archive SHA-256 | `{before['archive_sha256']}` |",
              "", f"unchanged = {str(unchanged).lower()}; changed_paths = {changed}.",
              "", "The issue875 LaTeX suite regenerates its tracked PDF; the runner restored the pre-run bytes."]
    (OUT / "FINAL_CLOSURE_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"final_closure_pass": final, "totals": totals,
                      "unchanged": unchanged, "restored": restored}, indent=2))
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
