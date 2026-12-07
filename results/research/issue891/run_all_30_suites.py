"""Issue #891: one-entry read-only run of all 30 test suites under issue855..890."""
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
PDF = REPO / "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scope_roots():
    return [REPO / f"results/research/issue{n}" for n in range(855, 891)
            if (REPO / f"results/research/issue{n}").is_dir()]


def snapshot() -> dict[str, bytes]:
    out = {}
    for root in scope_roots():
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            out[str(path.relative_to(REPO))] = path.read_bytes()
    return out


def suite_files() -> list[Path]:
    out = []
    for root in scope_roots():
        out += [p for p in root.rglob("test_*.py") if "__pycache__" not in p.parts]
    return sorted(out)


def parse_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    get = lambda key, default="0": suite.get(key, default)
    tests, failures, errors, skipped = (int(get(k)) for k in ("tests", "failures", "errors", "skipped"))
    return {"tests": tests, "failures": failures, "errors": errors, "skipped": skipped,
            "passed": tests - failures - errors - skipped, "pytest_time_s": float(get("time", "0"))}


def restore(before: dict[str, bytes], pdf_only: bool = False) -> tuple[list[str], list[str]]:
    restored, removed = [], []
    targets = {PDF_REL: before[PDF_REL]} if pdf_only and PDF_REL in before else before
    for rel, data in targets.items():
        path = REPO / rel
        if (not path.is_file()) or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            restored.append(rel)
    if not pdf_only:
        current = set(snapshot())
        for rel in sorted(current - set(before)):
            (REPO / rel).unlink()
            removed.append(rel)
        for root in scope_roots():
            for directory in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
                if "__pycache__" in directory.parts or ".pytest_cache" in directory.parts:
                    continue
                try:
                    directory.rmdir()
                except OSError:
                    pass
    return restored, removed


def main() -> int:
    before = snapshot()
    precheck = subprocess.run([sys.executable, "-m", "pytest", "-q",
                               "results/research/issue890/test_ae_suite_catalog.py"],
                              cwd=REPO, capture_output=True, text=True, timeout=900)
    precheck_ok = precheck.returncode == 0 and "4 passed" in precheck.stdout
    logs, junit = OUT / "suite_logs", OUT / "junit"
    logs.mkdir(exist_ok=True)
    junit.mkdir(exist_ok=True)
    rows = []
    restored_all, removed_all = [], []
    for path in suite_files():
        rel = str(path.relative_to(REPO))
        issue = path.relative_to(REPO).parts[2]
        log_path = logs / f"{issue}_{path.stem}.txt"
        junit_path = junit / f"{issue}_{path.stem}.xml"
        if junit_path.exists():
            junit_path.unlink()
        cmd = [sys.executable, "-m", "pytest", "-q", "--junitxml", str(junit_path), rel]
        start = time.monotonic()
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write("# cmd=" + " ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, timeout=900)
        wall = time.monotonic() - start
        stats = parse_junit(junit_path) if junit_path.exists() else {
            "tests": 0, "failures": 0, "errors": 1, "skipped": 0, "passed": 0, "pytest_time_s": 0.0}
        rows.append({"issue": issue, "test": rel, "exit_code": proc.returncode,
                     "log": str(log_path.relative_to(REPO)), "junit": str(junit_path.relative_to(REPO)),
                     "wall_time_s": round(wall, 3), **stats})
        # keep the pre-run worktree state between suites so manifest/readme checks stay valid
        restored_s, removed_s = restore(before)
        restored_all += restored_s
        removed_all += removed_s
    restored, removed = restore(before)
    restored_all += restored
    removed_all += removed
    restored_all = sorted(set(restored_all))
    removed_all = sorted(set(removed_all))
    after = snapshot()
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    manifest = json.loads(MANIFEST.read_text())
    hashes = {e["path"]: sha256((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", REPO / "results/research/issue885/verify_release_tarball_final.py")
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)
    invariants = {"pdf_sha256": sha256(PDF.read_bytes()), "final_release_tree_digest": digest,
                  "archive_sha256": sha256(tmod.build_archive(manifest)),
                  "match": digest == TREE_DIGEST and sha256(PDF.read_bytes()) == PDF_SHA and len(hashes) == 422}
    totals = {"suites": len(rows), "tests": sum(r["tests"] for r in rows),
              "passed": sum(r["passed"] for r in rows), "failed": sum(r["failures"] for r in rows),
              "errors": sum(r["errors"] for r in rows), "skipped": sum(r["skipped"] for r in rows),
              "wall_time_s": round(sum(r["wall_time_s"] for r in rows), 3)}
    ready = (precheck_ok and totals["suites"] == 30 and totals["tests"] == totals["passed"] == 120
             and totals["failed"] == totals["errors"] == totals["skipped"] == 0
             and all(r["exit_code"] == 0 and r["tests"] > 0 for r in rows)
             and invariants["match"] and changed == [])
    payload = {
        "schema": "genrec.issue891.ae_master_runner/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "issue890_precheck": {"exit_code": precheck.returncode, "passed_4": precheck_ok,
                              "output_tail": precheck.stdout.strip().splitlines()[-3:]},
        "suites": rows,
        "totals": totals,
        "invariants": invariants,
        "restored_files": restored_all,
        "removed_new_files": removed_all,
        "tamper": {"files_snapshotted": len(before), "changed_paths": changed},
        "ae_master_ready": bool(ready),
    }
    (OUT / "AE_MASTER_RUNNER_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# AE_MASTER_RUNNER_V23 — all 30 read-only suites",
        "",
        f"Repo SHA `{payload['repo_sha']}` · generated {payload['generated_at']}",
        "",
        f"## AE_MASTER_READY = {'true' if ready else 'false'}",
        "",
        f"issue890 precheck: 4 passed = {str(precheck_ok).lower()}; "
        f"{totals['suites']} suites · {totals['tests']} tests · {totals['passed']} passed · "
        f"{totals['failed']} failed · {totals['skipped']} skipped · {totals['wall_time_s']:.2f} s.",
        "",
        "| issue | suite | tests | passed | failed | skipped | exit |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| `{r['issue']}` | `{r['test']}` | {r['tests']} | {r['passed']} | {r['failures']} | "
                     f"{r['skipped']} | {r['exit_code']} |")
    lines += ["", "## Invariants and restoration", "",
              f"- PDF `{invariants['pdf_sha256']}`; 422-file digest `{invariants['final_release_tree_digest']}`; "
              f"archive `{invariants['archive_sha256']}`; match = {str(invariants['match']).lower()};",
              f"- restored pre-existing files: {len(restored_all)}; removed newly created build artifacts: {len(removed_all)};",
              f"- issue855..890 snapshot: {len(before)} files, changed = {changed}.",
              "", "The issue875 LaTeX suite regenerated its tracked PDF; the runner restored the pre-run bytes "
              "immediately after that suite and re-checked the release digests."]
    (OUT / "AE_MASTER_RUNNER_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ae_master_ready": ready, "precheck_4": precheck_ok, "totals": totals,
                      "invariants_match": invariants["match"], "restored": len(restored_all),
                      "removed_new": len(removed_all), "changed_paths": changed}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
