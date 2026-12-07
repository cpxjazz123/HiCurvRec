"""Issue #888: ACM AE badge self-evaluation and issue887 post-commit recheck (read-only)."""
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
PDF = REPO / "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
CLOSURE = REPO / "results/research/issue886/FINAL_CLOSURE_V23.json"
AE16 = REPO / "results/research/issue883/AE_VERIFY_FINAL_REPORT.json"
READINESS = REPO / "results/research/issue887/RELEASE_TAG_READINESS_V23.json"
ARCHIVE = REPO / "results/research/issue885/RELEASE_TARBALL_CHECK_FINAL.json"
RELEASE = REPO / "results/research/issue880/RELEASE_MANIFEST_V23.json"
README = REPO / "results/research/issue878/README_V23_ARTIFACT.md"
GUIDE = REPO / "results/research/issue860/REPRODUCE_GUIDE_V23.md"
CFF = OUT / "CITATION_V23.cff"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_evidence(path: Path) -> dict:
    return {"path": str(path.relative_to(REPO)), "bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes())}


def tamper_snapshot() -> dict[str, str]:
    out = {}
    for n in range(855, 888):
        root = REPO / f"results/research/issue{n}"
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            out[str(path.relative_to(REPO))] = sha256(path.read_bytes())
    return out


def load_archive_module():
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", REPO / "results/research/issue885/verify_release_tarball_final.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    before = tamper_snapshot()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                           "results/research/issue887/test_release_tag_readiness.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=600)
    selfcheck = {"exit_code": proc.returncode, "passed_4": "4 passed" in proc.stdout,
                 "output_tail": proc.stdout.strip().splitlines()[-3:]}

    manifest = json.loads(MANIFEST.read_text())
    hashes = {e["path"]: sha256((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    archive_sha = sha256(load_archive_module().build_archive(manifest))
    invariants = {"pdf_sha256": sha256(PDF.read_bytes()),
                  "final_release_tree_digest": digest,
                  "archive_sha256": archive_sha,
                  "release_files": len(hashes),
                  "match": digest == TREE_DIGEST and archive_sha == ARCHIVE_SHA
                           and sha256(PDF.read_bytes()) == PDF_SHA and len(hashes) == 422}
    after = tamper_snapshot()
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))

    closure = json.loads(CLOSURE.read_text())
    ae16 = json.loads(AE16.read_text())
    readiness = json.loads(READINESS.read_text())
    archive = json.loads(ARCHIVE.read_text())
    cff_text = CFF.read_text()
    cff_clean = (not ABS.search(cff_text) and not any(p.search(cff_text) for p in SECRETS)
                 and not PRIVATE_IP.search(cff_text))
    cff_keys = {line.split(":", 1)[0] for line in cff_text.splitlines() if ":" in line and not line.startswith(" ")}
    cff_ok = cff_clean and {"cff-version", "title", "type", "authors", "version",
                            "date-released", "repository-code"} <= cff_keys

    badges = [
        {"badge": "Available",
         "status": "PASS" if (manifest["counts"]["files"] == 422
                              and manifest["final_release_tree_digest"] == TREE_DIGEST
                              and archive["verdict"] == "DETERMINISTIC_MATCH"
                              and archive["restore"]["extracted_files"] == 422
                              and archive["restore"]["digest_match"] is True
                              and README.is_file() and CFF.is_file()) else "FAIL",
         "checks": {"manifest_files": manifest["counts"]["files"],
                    "manifest_digest": manifest["final_release_tree_digest"],
                    "archive_verdict": archive["verdict"],
                    "archive_restored": archive["restore"]["extracted_files"],
                    "readme_present": README.is_file(), "citation_present": CFF.is_file()},
         "evidence": [file_evidence(MANIFEST), file_evidence(RELEASE), file_evidence(README),
                      file_evidence(ARCHIVE), file_evidence(CFF)]},
        {"badge": "Functional",
         "status": "PASS" if (closure["final_closure_pass"] is True
                              and closure["totals"]["suites"] == 19
                              and closure["totals"]["passed"] == closure["totals"]["tests"] == 75
                              and closure["totals"]["failed"] == closure["totals"]["errors"] == 0
                              and closure["totals"]["skipped"] == 0
                              and ae16["ae_final_ready"] is True
                              and ae16["totals"]["suites"] == 16 and ae16["totals"]["passed"] == 62
                              and readiness["release_tag_ready"] is True) else "FAIL",
         "checks": {"closure_suites": closure["totals"]["suites"],
                    "closure_tests": closure["totals"]["tests"],
                    "closure_passed": closure["totals"]["passed"],
                    "closure_failed": closure["totals"]["failed"],
                    "closure_skipped": closure["totals"]["skipped"],
                    "ae16_suites": ae16["totals"]["suites"], "ae16_passed": ae16["totals"]["passed"],
                    "release_tag_ready": readiness["release_tag_ready"]},
         "evidence": [file_evidence(CLOSURE), file_evidence(AE16), file_evidence(READINESS),
                      file_evidence(PDF)]},
        {"badge": "Reusable",
         "status": "PASS" if (GUIDE.is_file() and README.is_file() and CFF.is_file()
                              and cff_ok and archive["archive"]["deterministic"] is True
                              and manifest["counts"]["files"] == 422) else "FAIL",
         "checks": {"reproduce_guide": GUIDE.is_file(), "readme": README.is_file(),
                    "citation_clean": cff_clean, "citation_keys_ok": cff_ok,
                    "archive_deterministic": archive["archive"]["deterministic"],
                    "manifest_files": manifest["counts"]["files"]},
         "evidence": [file_evidence(GUIDE), file_evidence(README), file_evidence(CFF),
                      file_evidence(MANIFEST), file_evidence(ARCHIVE)]},
    ]
    ready = (selfcheck["exit_code"] == 0 and selfcheck["passed_4"] and invariants["match"]
             and all(b["status"] == "PASS" for b in badges) and changed == [])
    payload = {
        "schema": "genrec.issue888.ae_badge_evaluation/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "issue887_selfcheck": selfcheck,
        "invariants": invariants,
        "badges": badges,
        "tamper": {"files_snapshotted": len(before), "changed_paths": changed},
        "citation": file_evidence(CFF),
        "ae_badges_ready": bool(ready),
    }
    (OUT / "AE_BADGE_EVALUATION_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# AE_BADGE_EVALUATION_V23 — ACM Artifact Evaluation self-assessment",
        "",
        f"Repo SHA `{payload['repo_sha']}` · generated {payload['generated_at']}",
        "",
        f"## AE_BADGES_READY = {'true' if ready else 'false'}",
        "",
        "| badge | status | evidence |",
        "|---|---|---|",
    ]
    for b in badges:
        lines.append(f"| **{b['badge']}** | **{b['status']}** | "
                     + ", ".join(f"`{e['path']}`" for e in b["evidence"]) + " |")
    lines += ["", "## Checks", ""]
    for b in badges:
        lines.append(f"### {b['badge']}")
        for key, value in b["checks"].items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    lines += ["## Post-commit recheck",
              "",
              f"- issue887 self-test: exit {selfcheck['exit_code']}, 4 passed = {str(selfcheck['passed_4']).lower()};",
              f"- PDF `{invariants['pdf_sha256']}`, 422-file digest `{invariants['final_release_tree_digest']}`, "
              f"archive `{invariants['archive_sha256']}`; match = {str(invariants['match']).lower()};",
              f"- issue855..887 files snapshotted: {len(before)}, changed = {changed};",
              f"- CITATION_V23.cff: `{payload['citation']['sha256']}`, clean = {str(cff_clean).lower()}.",
              ""]
    (OUT / "AE_BADGE_EVALUATION_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ae_badges_ready": ready,
                      "badges": {b["badge"]: b["status"] for b in badges},
                      "selfcheck_4_passed": selfcheck["passed_4"],
                      "invariants_match": invariants["match"],
                      "changed_paths": changed}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
