"""Issue #890: AE suite catalog for issue855..889 and reviewer handoff (read-only)."""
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
AE883 = REPO / "results/research/issue883/AE_VERIFY_FINAL_REPORT.json"
ENV = REPO / "results/research/issue889/ENV_REPRO_SPEC_V23.json"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
CHAIN = [
    ("issue886", "results/research/issue886/test_final_closure.py", 4),
    ("issue887", "results/research/issue887/test_release_tag_readiness.py", 4),
    ("issue888", "results/research/issue888/test_badge_evaluation.py", 4),
    ("issue889", "results/research/issue889/test_env_repro_spec.py", 5),
]
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot() -> dict[str, str]:
    out = {}
    for n in range(855, 890):
        root = REPO / f"results/research/issue{n}"
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            out[str(path.relative_to(REPO))] = sha256(path.read_bytes())
    return out


def test_files() -> list[Path]:
    out = []
    for n in range(855, 890):
        root = REPO / f"results/research/issue{n}"
        if root.is_dir():
            out += [p for p in root.rglob("test_*.py") if "__pycache__" not in p.parts]
    return sorted(out)


def main() -> int:
    before = snapshot()
    chain = []
    for issue, test, expected in CHAIN:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", test],
                              cwd=REPO, capture_output=True, text=True, timeout=600)
        passed = f"{expected} passed" in proc.stdout
        chain.append({"issue": issue, "test": test, "exit_code": proc.returncode,
                      "expected_passed": expected, "passed": passed,
                      "output_tail": proc.stdout.strip().splitlines()[-3:]})
    after = snapshot()
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))

    env = json.loads(ENV.read_text())
    closure = json.loads(CLOSURE.read_text())
    ae883 = json.loads(AE883.read_text())
    manifest = json.loads(MANIFEST.read_text())
    hashes = {e["path"]: sha256((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", REPO / "results/research/issue885/verify_release_tarball_final.py")
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)
    invariants = {
        "pdf_sha256": sha256(PDF.read_bytes()),
        "final_release_tree_digest": digest,
        "archive_sha256": sha256(tmod.build_archive(manifest)),
        "match": digest == TREE_DIGEST and sha256(PDF.read_bytes()) == PDF_SHA
                 and env["invariants"]["pdf_sha256"] == PDF_SHA
                 and env["invariants"]["final_release_tree_digest"] == TREE_DIGEST
                 and env["env_spec_ready"] is True,
    }

    closure_counts = {s["issue"]: s["tests"] for s in closure["suites"]}
    run_counts = {c["issue"]: c["expected_passed"] for c in chain}
    legacy = {}
    for issue in ("issue859", "issue860", "issue864", "issue867", "issue870", "issue877"):
        log = REPO / f"results/research/{issue}/PYTEST.log"
        match = re.search(r"(\d+) passed", log.read_text(errors="replace")) if log.is_file() else None
        legacy[issue] = int(match.group(1)) if match else None
    suites = []
    for path in test_files():
        issue = path.relative_to(REPO).parts[2]
        if issue in closure_counts:
            tests, source = closure_counts[issue], "issue886/FINAL_CLOSURE_V23.json"
        elif issue in run_counts:
            tests, source = run_counts[issue], "issue890 chain run"
        elif issue in legacy:
            tests, source = legacy[issue], f"{issue}/PYTEST.log (recorded run)"
        else:
            tests, source = None, "unknown"
        suites.append({"issue": issue, "path": str(path.relative_to(REPO)),
                       "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()),
                       "tests": tests, "count_source": source})
    total_tests = sum(s["tests"] for s in suites if s["tests"] is not None)
    catalog_ok = (len(suites) == 29 and total_tests == 116
                  and all(s["tests"] is not None for s in suites)
                  and closure["totals"]["suites"] == 19 and closure["totals"]["passed"] == 75
                  and set(s["issue"] for s in suites if s["issue"] in closure_counts) == set(closure_counts)
                  and all(c["issue"] in {s["issue"] for s in suites} for c in chain))
    chain_ok = all(c["exit_code"] == 0 and c["passed"] for c in chain)

    payload = {
        "schema": "genrec.issue890.ae_suite_catalog/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "chain": chain,
        "upstream_closure": {"suites": closure["totals"]["suites"],
                             "tests": closure["totals"]["tests"],
                             "passed": closure["totals"]["passed"],
                             "failed": closure["totals"]["failed"],
                             "skipped": closure["totals"]["skipped"]},
        "invariants": invariants,
        "suites": suites,
        "totals": {"suite_files": len(suites), "tests": total_tests,
                   "upstream_closure_tests": closure["totals"]["tests"]},
        "tamper": {"files_snapshotted": len(before), "changed_paths": changed},
        "catalog_ready": None,
    }
    json_text = json.dumps({k: v for k, v in payload.items() if k != "catalog_ready"}, indent=2) + "\n"
    dirty = [n for n, t in (("json", json_text),) if ABS.search(t) or any(p.search(t) for p in SECRETS)
             or PRIVATE_IP.search(t)]
    ready = chain_ok and invariants["match"] and catalog_ok and changed == [] and not dirty
    payload["catalog_ready"] = bool(ready)
    (OUT / "AE_SUITE_CATALOG_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# AE_ONE_CLICK_HANDOFF_V23 — reviewer handoff",
        "",
        f"Repo SHA `{payload['repo_sha']}` · generated {payload['generated_at']}",
        "",
        "## One-click read-only verification",
        "",
        "```bash",
        "python3 -m pytest -q results/research/issue886/test_final_closure.py      # 4 passed",
        "python3 -m pytest -q results/research/issue887/test_release_tag_readiness.py  # 4 passed",
        "python3 -m pytest -q results/research/issue888/test_badge_evaluation.py    # 4 passed",
        "python3 -m pytest -q results/research/issue889/test_env_repro_spec.py      # 5 passed",
        "```",
        "",
        f"Upstream closure (#886): {closure['totals']['suites']} suites / "
        f"{closure['totals']['tests']} tests / {closure['totals']['passed']} passed; "
        f"the catalog adds {len(suites) - closure['totals']['suites']} further read-only self-tests, "
        f"total **{len(suites)} suites / {total_tests} tests**.",
        "",
        "## Suite catalog (issue855..889)",
        "",
        "| issue | test file | tests | count source |",
        "|---|---|---:|---|",
    ]
    for s in suites:
        lines.append(f"| `{s['issue']}` | `{s['path']}` | {s['tests']} | {s['count_source']} |")
    lines += ["", "## Invariants", "",
              f"- PDF `{invariants['pdf_sha256']}`;",
              f"- 422-file digest `{invariants['final_release_tree_digest']}`;",
              f"- archive stream `{invariants['archive_sha256']}`;",
              f"- ENV_REPRO_SPEC_V23 ready = {env['env_spec_ready']}; match = {str(invariants['match']).lower()};",
              f"- issue855..889 snapshot: {len(before)} files, changed = {changed}.",
              "",
              "Environment: see `results/research/issue889/ENV_REPRO_SPEC_V23.json` and "
              "`REPRO_PLAYBOOK_V23.md` (Python 3.11.7 + pytest/PyYAML; torch only for training)."]
    md_text = "\n".join(lines) + "\n"
    (OUT / "AE_ONE_CLICK_HANDOFF_V23.md").write_text(md_text, encoding="utf-8")
    md_dirty = [n for n, t in (("md", md_text),) if ABS.search(t) or any(p.search(t) for p in SECRETS)
                or PRIVATE_IP.search(t)]
    print(json.dumps({"catalog_ready": ready, "chain": {c["issue"]: c["passed"] for c in chain},
                      "suites": len(suites), "tests": total_tests,
                      "invariants_match": invariants["match"], "changed": changed,
                      "md_dirty": md_dirty}, indent=2))
    return 0 if ready and not md_dirty else 1


if __name__ == "__main__":
    raise SystemExit(main())
