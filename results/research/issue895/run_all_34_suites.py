"""Issue #895: one-entry read-only run of all 34 test suites under issue855..894."""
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
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ORIGINAL_ARCHIVE = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
SANITIZED_ARCHIVE = "f5ea7a72a7c47807e51e9650363038169e575a280c6446d7013dc5b5cf159eec"
SANITIZED_BYTES = 2522069


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scope_roots():
    return [REPO / f"results/research/issue{n}" for n in range(855, 895)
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


def restore(before: dict[str, bytes]) -> tuple[list[str], list[str]]:
    restored, removed = [], []
    for rel, data in before.items():
        path = REPO / rel
        if (not path.is_file()) or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            restored.append(rel)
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
    digest_before = sha256("".join(f"{sha256(b)}  {p}\n" for p, b in sorted(before.items())).encode())

    pre = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "results/research/issue894/test_sanitized_tarball_restore.py"],
                         cwd=REPO, capture_output=True, text=True, timeout=900)
    (OUT / "PRECHECK.log").write_text(pre.stdout + (("\n" + pre.stderr) if pre.stderr else ""),
                                      encoding="utf-8")
    precheck_ok = pre.returncode == 0 and "5 passed" in pre.stdout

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
        restored_s, removed_s = restore(before)
        restored_all += restored_s
        removed_all += removed_s
    restored, removed = restore(before)
    restored_all += restored
    removed_all += removed
    restored_all = sorted(set(restored_all))
    removed_all = sorted(set(removed_all))

    after = snapshot()
    digest_after = sha256("".join(f"{sha256(b)}  {p}\n" for p, b in sorted(after.items())).encode())
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))

    manifest = json.loads(MANIFEST.read_text())
    hashes = {e["path"]: sha256((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    spec885 = importlib.util.spec_from_file_location(
        "closure_b885", REPO / "results/research/issue885/verify_release_tarball_final.py")
    b885 = importlib.util.module_from_spec(spec885)
    spec885.loader.exec_module(b885)
    original = b885.build_archive(manifest)
    spec893 = importlib.util.spec_from_file_location(
        "closure_b893", REPO / "results/research/issue893/sanitize_release_export.py")
    b893 = importlib.util.module_from_spec(spec893)
    spec893.loader.exec_module(b893)
    sanitized = b893.build_sanitized_archive(manifest)
    invariants = {
        "pdf_sha256": sha256(PDF.read_bytes()),
        "final_release_tree_digest": digest,
        "original_archive_sha256": sha256(original),
        "sanitized_archive_sha256": sha256(sanitized),
        "match": (sha256(PDF.read_bytes()) == PDF_SHA and digest == TREE_DIGEST
                  and sha256(original) == ORIGINAL_ARCHIVE and len(original) == 2522123
                  and sha256(sanitized) == SANITIZED_ARCHIVE and len(sanitized) == SANITIZED_BYTES
                  and len(hashes) == 422),
    }
    totals = {"suites": len(rows), "tests": sum(r["tests"] for r in rows),
              "passed": sum(r["passed"] for r in rows), "failed": sum(r["failures"] for r in rows),
              "errors": sum(r["errors"] for r in rows), "skipped": sum(r["skipped"] for r in rows),
              "wall_time_s": round(sum(r["wall_time_s"] for r in rows), 3)}
    ready = (precheck_ok and totals["suites"] == 34 and totals["tests"] == totals["passed"] == 140
             and totals["failed"] == totals["errors"] == totals["skipped"] == 0
             and all(r["exit_code"] == 0 and r["tests"] > 0 for r in rows)
             and invariants["match"] and changed == [] and digest_before == digest_after)
    payload = {
        "schema": "genrec.issue895.ae_grand_closure/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "issue894_precheck": {"command": ("python3 -m pytest -q -p no:cacheprovider "
                                          "results/research/issue894/test_sanitized_tarball_restore.py"),
                              "exit_code": pre.returncode, "passed_5": precheck_ok,
                              "output_tail": pre.stdout.strip().splitlines()[-3:],
                              "log": "results/research/issue895/PRECHECK.log"},
        "suites": rows,
        "totals": totals,
        "invariants": invariants,
        "restored_files": restored_all,
        "removed_new_files": removed_all,
        "snapshot_digest_before": digest_before,
        "snapshot_digest_after": digest_after,
        "tamper": {"files_snapshotted": len(before), "changed_paths": changed},
        "grand_closure_pass": bool(ready),
    }
    (OUT / "AE_GRAND_CLOSURE_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# AE_GRAND_CLOSURE_V23 — all 34 read-only suites",
        "",
        f"Repo SHA `{payload['repo_sha']}` · generated {payload['generated_at']}",
        "",
        f"## GRAND_CLOSURE_PASS = {'true' if ready else 'false'}",
        "",
        f"issue894 precheck: 5 passed = {str(precheck_ok).lower()}; "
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
              f"- PDF `{invariants['pdf_sha256']}`;",
              f"- 422-file digest `{invariants['final_release_tree_digest']}`;",
              f"- original archive `{invariants['original_archive_sha256']}`;",
              f"- sanitized archive `{invariants['sanitized_archive_sha256']}`;",
              f"- match = {str(invariants['match']).lower()};",
              f"- restored pre-existing files: {len(restored_all)}; removed newly created build artifacts: {len(removed_all)};",
              f"- issue855..894 snapshot: {len(before)} files, changed = {changed}.",
              "", "The issue875 LaTeX suite regenerated its tracked PDF; the runner restored the pre-run bytes "
              "after every suite and re-checked the release digests at the end."]
    (OUT / "AE_GRAND_CLOSURE_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"grand_closure_pass": ready, "precheck_5": precheck_ok, "totals": totals,
                      "invariants_match": invariants["match"], "restored": len(restored_all),
                      "removed_new": len(removed_all), "changed_paths": changed}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
