"""Issue #887: post-commit release-tag readiness scan (read-only)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
PDF = REPO / "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
MOTIFS = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
WIN = re.compile(r"\b[A-Za-z]:\\[^\s\"']+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}",
    r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")
TEXT_SUFFIXES = {".py", ".json", ".md", ".tex", ".txt", ".xml"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True,
                          capture_output=True, text=True).stdout


def scan_file(path: Path) -> dict:
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    return {"lines": len(lines),
            "absolute_path_lines": sum(1 for line in lines if ABS.search(line) or WIN.search(line)),
            "secret_lines": sum(1 for line in lines if any(p.search(line) for p in SECRETS)),
            "private_ip_lines": sum(1 for line in lines if PRIVATE_IP.search(line))}


def scope_issues() -> list[Path]:
    return [REPO / f"results/research/issue{n}" for n in range(880, 887)
            if (REPO / f"results/research/issue{n}").is_dir()]


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    release_paths = {e["path"] for e in manifest["entries"]}
    before = json.loads((REPO / "results/research/issue886/FINAL_CLOSURE_V23.json").read_text())["invariants"]["before"]

    proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                           "results/research/issue886/test_final_closure.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=600)
    selfcheck = {"exit_code": proc.returncode, "passed_4": "4 passed" in proc.stdout,
                 "output_tail": proc.stdout.strip().splitlines()[-3:]}

    hashes = {e["path"]: sha256((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", REPO / "results/research/issue885/verify_release_tarball_final.py")
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)
    after = {"pdf_sha256": sha256(PDF.read_bytes()),
             "manifest_file_sha256": sha256(MANIFEST.read_bytes()),
             "final_release_tree_digest": digest,
             "release_files": len(hashes),
             "archive_sha256": sha256(tmod.build_archive(manifest))}
    invariants_ok = (before == after and after["pdf_sha256"] == PDF_SHA
                     and after["final_release_tree_digest"] == TREE_DIGEST
                     and after["archive_sha256"] == ARCHIVE_SHA and after["release_files"] == 422)

    release_scan, other_scan, runtime_scan = [], [], []
    for root in scope_issues():
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
                continue
            parts = path.parts
            rel = str(path.relative_to(REPO))
            if "__pycache__" in parts or ".pytest_cache" in parts:
                continue
            stats = scan_file(path)
            row = {"path": rel, **stats}
            if "suite_logs" in parts or "junit" in parts:
                row["classification"] = "runtime_evidence_not_in_release_manifest"
                runtime_scan.append(row)
            elif rel in release_paths:
                release_scan.append(row)
            else:
                other_scan.append(row)
    release_bad = [r for r in release_scan if r["absolute_path_lines"] or r["secret_lines"] or r["private_ip_lines"]]
    other_bad = [r for r in other_scan if r["absolute_path_lines"] or r["secret_lines"] or r["private_ip_lines"]]
    runtime_secret_bad = [r for r in runtime_scan if r["secret_lines"] or r["private_ip_lines"]]
    runtime_abs = [r["path"] for r in runtime_scan if r["absolute_path_lines"]]

    tracked_pycache = [p for p in git("ls-files", "results/research").splitlines()
                       if re.match(r"results/research/issue88[0-6]/.*(__pycache__|\.pyc$)", p)]
    on_disk_caches = [str(p.relative_to(REPO)) for p in
                      (REPO / "results/research").glob("issue88[0-6]/__pycache__")]

    status = git("status", "--porcelain=v1", "--untracked-files=no").splitlines()
    staged = git("diff", "--cached", "--name-only").splitlines()
    dirty = [line for line in status + staged
             if re.match(r"results/research/issue8(5[5-9]|[6-7][0-9]|8[0-5])/", line[3:].strip())
             or re.match(r"stage2_RQ-VAE/TIGER_2018_graph(wedge|m4|m3|recip|ffl)_geokernel_", line[3:].strip())]
    motif_state = {tree: {"exists": (REPO / tree).is_dir(),
                          "trainer": (REPO / tree / "train_rqvae.py").is_file(),
                          "dirty": any(line[3:].strip().startswith(tree) for line in status + staged)}
                   for tree in MOTIFS}
    untracked_new = [line[3:] for line in git("status", "--porcelain=v1", "--untracked-files=all").splitlines()
                     if line.startswith("??") and line[3:].startswith("results/research/issue886/")]

    ready = (selfcheck["exit_code"] == 0 and selfcheck["passed_4"] and invariants_ok
             and not release_bad and not other_bad and not runtime_secret_bad
             and not tracked_pycache and not dirty
             and all(v["exists"] and v["trainer"] and not v["dirty"] for v in motif_state.values()))
    payload = {
        "schema": "genrec.issue887.release_tag_readiness/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": git("rev-parse", "HEAD").strip(),
        "python": sys.version.split()[0],
        "issue886_selfcheck": selfcheck,
        "invariants": {"before": before, "after": after, "match": invariants_ok},
        "compliance": {
            "release_scope_files": len(release_scan),
            "release_scope_violations": release_bad,
            "other_issue_files": len(other_scan),
            "other_issue_violations": other_bad,
            "runtime_evidence_files": len(runtime_scan),
            "runtime_evidence_absolute_paths": runtime_abs,
            "runtime_evidence_secret_or_ip_violations": runtime_secret_bad,
            "runtime_evidence_classification": "runtime logs/JUnit are not part of the 422-file release manifest",
            "tracked_pycache": tracked_pycache,
            "ignored_on_disk_caches": on_disk_caches,
        },
        "git": {"dirty_tracked_in_scope": dirty, "motif_trees": motif_state,
                "untracked_new_issue886_files": len(untracked_new)},
        "release_tag_ready": bool(ready),
    }
    (OUT / "RELEASE_TAG_READINESS_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# RELEASE_TAG_READINESS_V23 — release tag readiness",
        "",
        f"Repo SHA `{payload['repo_sha']}` · Python {payload['python']} · generated {payload['generated_at']}",
        "",
        f"## RELEASE_TAG_READY = {'true' if ready else 'false'}",
        "",
        f"- issue886 self-test: exit {selfcheck['exit_code']}, 4 passed = {str(selfcheck['passed_4']).lower()};",
        f"- invariants: PDF `{after['pdf_sha256']}`, 422-file digest `{after['final_release_tree_digest']}`, "
        f"archive `{after['archive_sha256']}`; match = {str(invariants_ok).lower()};",
        f"- release scope: {len(release_scan)} files, violations = {len(release_bad)};",
        f"- other issue files: {len(other_scan)} files, violations = {len(other_bad)};",
        f"- runtime evidence: {len(runtime_scan)} files with machine paths, classified non-release; "
        f"secret/IP violations = {len(runtime_secret_bad)};",
        f"- tracked __pycache__/.pyc: {len(tracked_pycache)};",
        f"- dirty tracked files in issue855..885 + five motif trees: {len(dirty)};",
        f"- untracked new issue886 files (expected before commit): {len(untracked_new)}.",
        "",
        "| motif tree | exists | trainer | dirty |",
        "|---|---|---|---|",
    ]
    for tree, state in motif_state.items():
        lines.append(f"| `{tree}` | {state['exists']} | {state['trainer']} | {state['dirty']} |")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"release_tag_ready": ready, "selfcheck": selfcheck,
                      "invariants_match": invariants_ok,
                      "release_violations": len(release_bad), "other_violations": len(other_bad),
                      "runtime_abs_files": len(runtime_abs), "tracked_pycache": len(tracked_pycache),
                      "dirty_tracked": len(dirty)}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
