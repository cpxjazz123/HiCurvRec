#!/usr/bin/env python3
"""Issue #892: idempotency seal over issue855..891 (read-only, no training).

Re-runs the issue891 suite, recomputes the five core builders into an isolated
directory, requires byte-identical artifacts modulo documented volatile fields,
audits leakage, and proves the issue855..891 snapshot is unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RECOMPUTE = OUT / "_recompute"
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")
ANY_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
SENTINEL = {"__volatile__": True}

# name -> (artifact, recompute relative to RECOMPUTE, builder source, volatile paths)
ARTIFACTS = {
    "issue880_release_manifest": (
        "results/research/issue880/RELEASE_MANIFEST_V23.json",
        "issue880/RELEASE_MANIFEST_V23.json",
        "results/research/issue880/build_release_manifest.py",
        [["repo_sha"]],
    ),
    "issue884_final_index": (
        "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json",
        "issue884/RELEASE_MANIFEST_V23_FINAL.json",
        "results/research/issue884/build_final_index.py",
        [["repo_sha"]],
    ),
    "issue885_archive_stream": (
        "results/research/issue885/RELEASE_TARBALL_CHECK_FINAL.json",
        "issue885/RELEASE_TARBALL_CHECK_FINAL.json",
        "results/research/issue885/verify_release_tarball_final.py",
        [],
    ),
    "issue889_env_spec": (
        "results/research/issue889/ENV_REPRO_SPEC_V23.json",
        "issue889/ENV_REPRO_SPEC_V23.json",
        "results/research/issue889/build_env_spec.py",
        [["generated_at"], ["repo_sha"], ["issue888_selfcheck", "output_tail"]],
    ),
    "issue890_suite_catalog": (
        "results/research/issue890/AE_SUITE_CATALOG_V23.json",
        "issue890/AE_SUITE_CATALOG_V23.json",
        "results/research/issue890/build_ae_catalog.py",
        [["generated_at"], ["repo_sha"], ["chain", "*", "output_tail"]],
    ),
}
COMPANION_MD = {
    "issue880_release_manifest": "results/research/issue880/RELEASE_MANIFEST_V23.md",
    "issue884_final_index": "results/research/issue884/ARTIFACT_FINAL_INDEX.md",
    "issue889_env_spec": "results/research/issue889/REPRO_PLAYBOOK_V23.md",
    "issue890_suite_catalog": "results/research/issue890/AE_ONE_CLICK_HANDOFF_V23.md",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def snapshot() -> dict[str, str]:
    out = {}
    for n in range(855, 892):
        root = REPO / f"results/research/issue{n}"
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            rel = str(path.relative_to(REPO))
            if not path.is_file() or EXCLUDE_DIRS & set(rel.split("/")):
                continue
            out[rel] = sha256_file(path)
    return out


def tree_digest(snap: dict[str, str]) -> str:
    lines = "".join(f"{h}  {p}\n" for p, h in sorted(snap.items()))
    return sha256_bytes(lines.encode("utf-8"))


def get_in(obj, segments):
    cur = obj
    for seg in segments:
        cur = cur[int(seg)] if isinstance(cur, list) else cur[seg]
    return cur


def expand(obj, segments) -> list[list]:
    results = [[]]
    for seg in segments:
        nxt = []
        for prefix in results:
            node = get_in(obj, prefix) if prefix else obj
            if seg == "*" and isinstance(node, list):
                nxt.extend(prefix + [i] for i in range(len(node)))
            else:
                nxt.append(prefix + [seg])
        results = nxt
    return results


def set_in(obj, segments, value) -> None:
    cur = obj
    for seg in segments[:-1]:
        cur = cur[int(seg)] if isinstance(cur, list) else cur[seg]
    last = segments[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def masked(obj, volatile_paths):
    dup = copy.deepcopy(obj)
    for segments in volatile_paths:
        for concrete in expand(dup, segments):
            set_in(dup, concrete, SENTINEL)
    return dup


def diff_paths(a, b, prefix: str = "") -> list[str]:
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(prefix + key)
            else:
                out.extend(diff_paths(a[key], b[key], prefix + key + "."))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(prefix + "len")
        for index, (x, y) in enumerate(zip(a, b)):
            out.extend(diff_paths(x, y, prefix + str(index) + "."))
    elif a != b:
        out.append(prefix.rstrip("."))
    return out


def substituted_text(recomputed: dict, committed: dict, volatile_paths) -> str:
    dup = copy.deepcopy(recomputed)
    for segments in volatile_paths:
        for concrete in expand(committed, segments):
            set_in(dup, concrete, get_in(committed, concrete))
    return json.dumps(dup, indent=2) + "\n"


def load_builder(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan_text(text: str, generic_ip: bool) -> dict:
    return {
        "absolute_paths": len(ABS.findall(text)),
        "secrets": sum(len(p.findall(text)) for p in SECRETS),
        "private_ips": len(PRIVATE_IP.findall(text)),
        "ipv4": len(ANY_IP.findall(text)) if generic_ip else 0,
    }


def main() -> int:
    before = snapshot()
    digest_before = tree_digest(before)

    # C1: read-only re-run of the issue891 suite.
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "results/research/issue891/test_ae_master_runner.py"],
        cwd=REPO, capture_output=True, text=True, timeout=600, env=env)
    (OUT / "PYTEST_891_REVERIFY.log").write_text(
        proc.stdout + (("\n" + proc.stderr) if proc.stderr else ""), encoding="utf-8")
    master = json.loads((REPO / "results/research/issue891/AE_MASTER_RUNNER_V23.json").read_text())
    c1_ok = (proc.returncode == 0 and "4 passed" in proc.stdout
             and master["ae_master_ready"] is True
             and master["totals"]["suites"] == 30
             and master["totals"]["tests"] == master["totals"]["passed"] == 120
             and master["totals"]["failed"] == master["totals"]["errors"] == master["totals"]["skipped"] == 0)

    # C2: recompute the five builders into an isolated directory.
    for rel, (_, recompute_rel, _, _) in ARTIFACTS.items():
        (REPO / RECOMPUTE / Path(recompute_rel).parent).mkdir(parents=True, exist_ok=True)
    modules = {}
    env_backup = dict(os.environ)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTEST_ADDOPTS"] = "-p no:cacheprovider"
    builder_exit = {}
    try:
        for name, (_, recompute_rel, builder_rel, _) in ARTIFACTS.items():
            module = load_builder(builder_rel, f"seal_{name}")
            module.OUT = RECOMPUTE / Path(recompute_rel).parent
            rc = module.main()
            builder_exit[name] = 0 if rc is None else int(rc)
            modules[name] = module
    finally:
        os.environ.clear()
        os.environ.update(env_backup)
    for stale in RECOMPUTE.rglob("*.md"):
        stale.unlink()

    builders = {}
    builders_ok = True
    for name, (artifact_rel, recompute_rel, _, volatile_paths) in ARTIFACTS.items():
        committed_bytes = (REPO / artifact_rel).read_bytes()
        recompute_path = RECOMPUTE / recompute_rel
        recomputed_bytes = recompute_path.read_bytes()
        committed = json.loads(committed_bytes)
        recomputed = json.loads(recomputed_bytes)
        normalized = substituted_text(recomputed, committed, volatile_paths)
        differences = diff_paths(masked(recomputed, volatile_paths), masked(committed, volatile_paths))
        record = {
            "artifact": artifact_rel,
            "recompute_path": str(recompute_path.relative_to(REPO)),
            "builder": ARTIFACTS[name][2],
            "builder_exit_code": builder_exit[name],
            "committed_sha256": sha256_bytes(committed_bytes),
            "recomputed_sha256": sha256_bytes(recomputed_bytes),
            "normalized_sha256": sha256_bytes(normalized.encode("utf-8")),
            "volatile_paths": volatile_paths,
            "byte_identical": normalized.encode("utf-8") == committed_bytes,
            "non_volatile_differences": differences,
            "identity": {},
        }
        if name == "issue880_release_manifest":
            record["identity"] = {"files": committed["counts"]["files"],
                                  "bytes": committed["counts"]["bytes"],
                                  "release_tree_digest": committed["release_tree_digest"]}
        elif name == "issue884_final_index":
            record["identity"] = {"files": committed["counts"]["files"],
                                  "bytes": committed["counts"]["bytes"],
                                  "final_release_tree_digest": committed["final_release_tree_digest"],
                                  "subset_consistent": committed["previous_release"]["subset_consistent"]}
        elif name == "issue885_archive_stream":
            record["identity"] = {"archive_sha256": committed["archive"]["sha256"],
                                  "bytes": committed["archive"]["bytes"],
                                  "files": committed["manifest"]["files"],
                                  "final_release_tree_digest": committed["manifest"]["final_release_tree_digest"],
                                  "verdict": committed["verdict"]}
        elif name == "issue889_env_spec":
            record["identity"] = {"env_spec_ready": committed["env_spec_ready"],
                                  "files_snapshotted": committed["tamper"]["files_snapshotted"],
                                  "changed_paths": committed["tamper"]["changed_paths"],
                                  "file_counts": committed["file_counts"]}
        elif name == "issue890_suite_catalog":
            record["identity"] = {"catalog_ready": committed["catalog_ready"],
                                  "suites": committed["totals"]["suite_files"],
                                  "tests": committed["totals"]["tests"],
                                  "files_snapshotted": committed["tamper"]["files_snapshotted"],
                                  "changed_paths": committed["tamper"]["changed_paths"]}
        if not (record["byte_identical"] and not differences and builder_exit[name] == 0):
            builders_ok = False
        builders[name] = record

    # C3: leak scan over committed + recomputed build outputs.
    targets = []
    for name, (artifact_rel, recompute_rel, _, _) in ARTIFACTS.items():
        targets.append(artifact_rel)
        targets.append(str(Path(RECOMPUTE / recompute_rel).relative_to(REPO)))
        if name in COMPANION_MD:
            targets.append(COMPANION_MD[name])
    findings = []
    for rel in targets:
        text = (REPO / rel).read_text(errors="replace")
        hits = scan_text(text, generic_ip=True)
        bad = {k: v for k, v in hits.items() if v}
        if bad:
            findings.append({"path": rel, "hits": bad})
    leak_clean = not findings

    # Archive stream audit (build output) + frozen release content audit.
    manifest = json.loads((REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    b885 = modules["issue885_archive_stream"]
    stream = b885.build_archive(manifest)
    pairs, mtime_zero, uid_zero, meta_clean = b885.restore(stream)
    names = [name for name, _ in pairs]
    name_violations = [name for name in names
                       if name.startswith("/") or ".." in Path(name).parts
                       or EXCLUDE_DIRS & set(Path(name).parts)]
    abs_paths = []
    secrets_hits = private_ips = 0
    for entry in manifest["entries"]:
        if Path(entry["path"]).suffix not in {".py", ".md", ".json", ".tex"}:
            continue
        text = (REPO / entry["path"]).read_text(errors="replace")
        occurrences = len(ABS.findall(text))
        if occurrences:
            abs_paths.append({"path": entry["path"], "occurrences": occurrences})
        secrets_hits += sum(len(p.findall(text)) for p in SECRETS)
        private_ips += len(PRIVATE_IP.findall(text))
    release_audit = {
        "archive_members": len(names),
        "archive_sha256": sha256_bytes(stream),
        "archive_bytes": len(stream),
        "member_name_violations": name_violations,
        "mtime_zero": mtime_zero,
        "uid_gid_zero": uid_zero,
        "uname_gname_empty": meta_clean,
        "text_scope": "members with suffix .py/.md/.json/.tex",
        "secrets_hits": secrets_hits,
        "private_ip_hits": private_ips,
        "preexisting_absolute_paths": abs_paths,
        "note": ("Absolute-path strings are pre-existing in the frozen release corpus; this issue "
                 "forbids modifying results/research/issue855..891. They are not produced by the "
                 "builders and do not affect the deterministic build outputs."),
    }

    after = snapshot()
    digest_after = tree_digest(after)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    snapshot_ok = changed == [] and digest_before == digest_after and len(before) == len(after)

    invariants_pdf = sha256_file(REPO / PDF_REL)
    hashes = {e["path"]: sha256_file(REPO / e["path"]) for e in manifest["entries"]}
    invariants_digest = sha256_bytes(
        "".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode("utf-8"))
    archive_committed = builders["issue885_archive_stream"]["identity"]["archive_sha256"]
    archive_recomputed = sha256_bytes(stream)
    invariants_match = (
        invariants_pdf == PDF_SHA and invariants_digest == TREE_DIGEST
        and archive_committed == ARCHIVE_SHA and archive_recomputed == ARCHIVE_SHA
        and master["invariants"]["match"] is True)

    payload = {
        "schema": "genrec.issue892.idempotency_seal/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "constraints": {"training_started": False, "modified_existing_files": False},
        "scope": {"issues": "855..891", "snapshot_excludes": sorted(EXCLUDE_DIRS)},
        "snapshot": {"files_snapshotted": len(before), "tree_digest_before": digest_before,
                     "tree_digest_after": digest_after, "changed_paths": changed},
        "issue891_reverify": {
            "command": ("python3 -m pytest -q -p no:cacheprovider "
                        "results/research/issue891/test_ae_master_runner.py"),
            "exit_code": proc.returncode,
            "passed_4": "4 passed" in proc.stdout,
            "output_tail": proc.stdout.strip().splitlines()[-3:],
            "log": "results/research/issue892/PYTEST_891_REVERIFY.log",
            "report": {"path": "results/research/issue891/AE_MASTER_RUNNER_V23.json",
                       "sha256": before["results/research/issue891/AE_MASTER_RUNNER_V23.json"],
                       "ae_master_ready": master["ae_master_ready"],
                       "totals": master["totals"]},
        },
        "builders": builders,
        "invariants": {"pdf_sha256": invariants_pdf,
                       "final_release_tree_digest": invariants_digest,
                       "archive_sha256": archive_recomputed,
                       "match": invariants_match},
        "leak_scan": {
            "patterns": {"absolute_path": ABS.pattern,
                         "secret": [p.pattern for p in SECRETS],
                         "private_ip": PRIVATE_IP.pattern,
                         "ipv4": ANY_IP.pattern},
            "targets": targets,
            "findings": findings,
            "clean": leak_clean,
        },
        "release_content_audit": release_audit,
        "idempotency_seal_pass": bool(c1_ok and builders_ok and snapshot_ok and leak_clean
                                      and invariants_match),
    }
    text = json.dumps(payload, indent=2) + "\n"
    self_findings = []
    if ABS.search(text) or any(p.search(text) for p in SECRETS) or PRIVATE_IP.search(text):
        self_findings.append("seal_text")
    if self_findings:
        payload["idempotency_seal_pass"] = False
        payload["leak_scan"]["self_findings"] = self_findings
    (OUT / "AE_IDEMPOTENCY_SEAL_V23.json").write_text(text, encoding="utf-8")
    print(json.dumps({
        "idempotency_seal_pass": payload["idempotency_seal_pass"],
        "issue891": {"exit": proc.returncode, "passed_4": "4 passed" in proc.stdout},
        "builders": {k: {"byte_identical": v["byte_identical"],
                         "diffs": v["non_volatile_differences"]} for k, v in builders.items()},
        "snapshot": {"files": len(before), "changed": changed,
                     "digest_equal": digest_before == digest_after},
        "invariants": payload["invariants"],
        "leak_clean": leak_clean,
        "release_content_abs_paths": len(abs_paths),
        "self_findings": self_findings,
    }, indent=2))
    return 0 if payload["idempotency_seal_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
