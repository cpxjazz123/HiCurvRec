#!/usr/bin/env python3
"""Issue #893: sanitized in-memory release export (read-only, no training).

Rebuilds the original 422-member archive, replaces the repo-root prefix with
`<REPO_ROOT>` in the 4 historical files only, and proves the derived stream is
deterministic, 418/422 members byte-identical, and fully leak-free.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
PLACEHOLDER = b"<REPO_ROOT>"
ROOT_BYTES = str(REPO).encode("utf-8")
MANIFEST_REL = "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
SEAL_REL = "results/research/issue892/AE_IDEMPOTENCY_SEAL_V23.json"
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ORIGINAL_ARCHIVE = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
ORIGINAL_BYTES = 2522123
EXPECTED_FILES = {
    "results/research/issue856/stage2_metrics.py": 1,
    "results/research/issue857/REPRODUCIBILITY_MANIFEST.json": 5,
    "results/research/issue866/stage2_metrics.py": 1,
    "results/research/issue868/REFERENCE_PROVENANCE_V23.json": 60,
}
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def snapshot() -> dict[str, str]:
    out = {}
    for n in range(855, 893):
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
    return sha256_bytes("".join(f"{h}  {p}\n" for p, h in sorted(snap.items())).encode("utf-8"))


def load_issue885():
    spec = importlib.util.spec_from_file_location(
        "sanitize_src_issue885",
        REPO / "results/research/issue885/verify_release_tarball_final.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_archive(manifest: dict) -> bytes:
    return load_issue885().build_archive(manifest)


def detect_absolute_prefix(manifest: dict) -> dict[str, int]:
    """Count repo-root prefix occurrences across all release members."""
    detected = {}
    for entry in manifest["entries"]:
        data = (REPO / entry["path"]).read_bytes()
        count = data.count(ROOT_BYTES)
        if count:
            detected[entry["path"]] = count
    return detected


def build_sanitized_archive(manifest: dict) -> bytes:
    detected = detect_absolute_prefix(manifest)
    if detected != EXPECTED_FILES:
        raise ValueError(f"unexpected sanitization set: {detected!r}")
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for entry in sorted(manifest["entries"], key=lambda e: e["path"]):
            data = (REPO / entry["path"]).read_bytes()
            if entry["path"] in detected:
                data = data.replace(ROOT_BYTES, PLACEHOLDER)
            info = tarfile.TarInfo(entry["path"])
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    gz = io.BytesIO()
    with gzip.GzipFile(fileobj=gz, mode="wb", compresslevel=9, mtime=0) as handle:
        handle.write(raw.getvalue())
    return gz.getvalue()


def restore(stream: bytes):
    pairs = []
    mtime_zero = uid_zero = meta_clean = True
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:gz") as tar:
        for member in tar:
            data = tar.extractfile(member).read()
            pairs.append((member.name, data))
            if member.mtime != 0:
                mtime_zero = False
            if member.uid != 0 or member.gid != 0:
                uid_zero = False
            if member.uname != "" or member.gname != "" or member.mode != 0o644:
                meta_clean = False
    return pairs, mtime_zero, uid_zero, meta_clean


def scan_member(data: bytes) -> dict[str, int]:
    text = data.decode("utf-8", errors="replace")
    return {
        "absolute_paths": len(ABS.findall(text)),
        "secrets": sum(len(p.findall(text)) for p in SECRETS),
        "private_ips": len(PRIVATE_IP.findall(text)),
        "root_prefix_hits": data.count(ROOT_BYTES),
    }


def main() -> int:
    before = snapshot()
    digest_before = tree_digest(before)

    # C1: read-only re-run of the issue892 suite.
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "results/research/issue892/test_idempotency_seal.py"],
        cwd=REPO, capture_output=True, text=True, timeout=600, env=env)
    (OUT / "PYTEST_892_REVERIFY.log").write_text(
        proc.stdout + (("\n" + proc.stderr) if proc.stderr else ""), encoding="utf-8")
    seal = json.loads((REPO / SEAL_REL).read_text())
    c1_ok = (proc.returncode == 0 and "5 passed" in proc.stdout
             and seal["idempotency_seal_pass"] is True
             and seal["invariants"]["match"] is True
             and seal["invariants"]["pdf_sha256"] == PDF_SHA
             and seal["invariants"]["final_release_tree_digest"] == TREE_DIGEST
             and seal["invariants"]["archive_sha256"] == ORIGINAL_ARCHIVE)

    manifest = json.loads((REPO / MANIFEST_REL).read_text())
    original = original_archive(manifest)
    original_ok = (sha256_bytes(original) == ORIGINAL_ARCHIVE
                   and len(original) == ORIGINAL_BYTES)

    detected = detect_absolute_prefix(manifest)
    detected_ok = detected == EXPECTED_FILES and sum(detected.values()) == 67
    first = build_sanitized_archive(manifest)
    second = build_sanitized_archive(manifest)
    deterministic = first == second
    pairs, mtime_zero, uid_zero, meta_clean = restore(first)
    by_path = {name: data for name, data in pairs}
    names = [name for name, _ in pairs]
    names_sorted = names == sorted(names)

    expected = {e["path"]: e["sha256"] for e in manifest["entries"]}
    unchanged = sanitized = 0
    sanitized_sha = {}
    member_checks_ok = True
    for rel, old_sha in expected.items():
        data = by_path[rel]
        if rel in EXPECTED_FILES:
            sanitized += 1
            original_data = (REPO / rel).read_bytes()
            want = original_data.replace(ROOT_BYTES, PLACEHOLDER)
            sanitized_sha[rel] = sha256_bytes(data)
            if not (data == want and data != original_data and old_sha != sanitized_sha[rel]):
                member_checks_ok = False
            text = data.decode("utf-8")
            if rel.endswith(".py"):
                ast.parse(text)
            else:
                json.loads(text)
        else:
            unchanged += 1
            if sha256_bytes(data) != old_sha:
                member_checks_ok = False
    members_ok = (len(by_path) == len(expected) == 422 and unchanged == 418
                  and sanitized == 4 and member_checks_ok and names_sorted
                  and mtime_zero and uid_zero and meta_clean)

    # C3: full 422-member compliance scan.
    totals = {"absolute_paths": 0, "secrets": 0, "private_ips": 0, "root_prefix_hits": 0}
    name_violations = []
    for name, data in pairs:
        if (name.startswith("/") or ".." in Path(name).parts
                or EXCLUDE_DIRS & set(Path(name).parts)):
            name_violations.append(name)
        hits = scan_member(data)
        for key in totals:
            totals[key] += hits[key]
    compliance_clean = (not any(totals.values()) and not name_violations)

    sanitized_tree = sha256_bytes(
        "".join(f"{sha256_bytes(by_path[e['path']])}  {e['path']}\n"
                for e in sorted(manifest["entries"], key=lambda e: e["path"])).encode("utf-8"))

    after = snapshot()
    digest_after = tree_digest(after)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    snapshot_ok = changed == [] and digest_before == digest_after and len(before) == len(after)

    payload = {
        "schema": "genrec.issue893.sanitized_release_export/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "constraints": {"training_started": False, "modified_existing_files": False,
                        "tarball_written": False},
        "issue892_reverify": {
            "command": ("python3 -m pytest -q -p no:cacheprovider "
                        "results/research/issue892/test_idempotency_seal.py"),
            "exit_code": proc.returncode,
            "passed_5": "5 passed" in proc.stdout,
            "output_tail": proc.stdout.strip().splitlines()[-3:],
            "log": "results/research/issue893/PYTEST_892_REVERIFY.log",
            "seal": {"path": SEAL_REL, "sha256": before[SEAL_REL],
                     "idempotency_seal_pass": seal["idempotency_seal_pass"],
                     "invariants": seal["invariants"]},
        },
        "original": {
            "manifest": {"path": MANIFEST_REL, "sha256": sha256_file(REPO / MANIFEST_REL)},
            "files": manifest["counts"]["files"],
            "final_release_tree_digest": manifest["final_release_tree_digest"],
            "archive_sha256": sha256_bytes(original),
            "archive_bytes": len(original),
        },
        "sanitization": {
            "replacement": PLACEHOLDER.decode("utf-8"),
            "root_prefix_bytes": len(ROOT_BYTES),
            "detected_files": [{"path": p, "occurrences": c} for p, c in detected.items()],
            "total_occurrences": sum(detected.values()),
        },
        "archive": {
            "format": "tar.gz (PAX, gzip mtime=0)",
            "bytes": len(first),
            "sha256": sha256_bytes(first),
            "second_build_sha256": sha256_bytes(second),
            "deterministic": deterministic,
            "tarball_written": False,
        },
        "members": {"total": len(by_path), "unchanged": unchanged, "sanitized": sanitized,
                    "sanitized_sha256": sanitized_sha,
                    "sanitized_tree_digest": sanitized_tree},
        "restore": {"extracted_files": len(pairs), "names_sorted": names_sorted,
                    "mtime_zero": mtime_zero, "uid_gid_zero": uid_zero,
                    "uname_gname_empty": meta_clean},
        "compliance": {
            "absolute_paths": totals["absolute_paths"],
            "secrets": totals["secrets"],
            "private_ips": totals["private_ips"],
            "root_prefix_hits": totals["root_prefix_hits"],
            "member_name_violations": name_violations,
            "clean": compliance_clean,
        },
        "snapshot": {"files_snapshotted": len(before), "tree_digest_before": digest_before,
                     "tree_digest_after": digest_after, "changed_paths": changed},
        "sanitized_release_export_pass": None,
    }
    text = json.dumps({k: v for k, v in payload.items()
                       if k != "sanitized_release_export_pass"}, indent=2) + "\n"
    dirty = bool(ABS.search(text) or any(p.search(text) for p in SECRETS)
                 or PRIVATE_IP.search(text))
    ready = bool(c1_ok and original_ok and detected_ok and deterministic and members_ok
                 and compliance_clean and snapshot_ok and not dirty)
    payload["sanitized_release_export_pass"] = ready
    (OUT / "SANITIZED_RELEASE_EXPORT_V23.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "sanitized_release_export_pass": ready,
        "issue892": {"exit": proc.returncode, "passed_5": "5 passed" in proc.stdout},
        "original": {"sha256": sha256_bytes(original), "bytes": len(original)},
        "sanitized": {"sha256": sha256_bytes(first), "bytes": len(first),
                      "deterministic": deterministic},
        "detected": detected,
        "compliance": payload["compliance"],
        "snapshot": {"files": len(before), "changed": changed,
                     "digest_equal": digest_before == digest_after},
        "self_dirty": dirty,
    }, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
