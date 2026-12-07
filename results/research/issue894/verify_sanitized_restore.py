#!/usr/bin/env python3
"""Issue #894: in-memory restore verification of the sanitized release stream (read-only)."""
from __future__ import annotations

import ast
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
EXPORT_REL = "results/research/issue893/SANITIZED_RELEASE_EXPORT_V23.json"
EXPORTER_REL = "results/research/issue893/sanitize_release_export.py"
SEAL_REL = "results/research/issue892/AE_IDEMPOTENCY_SEAL_V23.json"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ORIGINAL_ARCHIVE = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
SANITIZED_ARCHIVE = "f5ea7a72a7c47807e51e9650363038169e575a280c6446d7013dc5b5cf159eec"
SANITIZED_BYTES = 2522069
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
    for n in range(855, 894):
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


def load_exporter():
    spec = importlib.util.spec_from_file_location("restore_src_issue893", REPO / EXPORTER_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def main() -> int:
    before = snapshot()
    digest_before = tree_digest(before)

    # C1: read-only re-run of the issue893 suite.
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "results/research/issue893/test_sanitized_release_export.py"],
        cwd=REPO, capture_output=True, text=True, timeout=600, env=env)
    (OUT / "PYTEST_893_REVERIFY.log").write_text(
        proc.stdout + (("\n" + proc.stderr) if proc.stderr else ""), encoding="utf-8")
    export = json.loads((REPO / EXPORT_REL).read_text())
    seal = json.loads((REPO / SEAL_REL).read_text())
    c1_ok = (proc.returncode == 0 and "6 passed" in proc.stdout
             and export["sanitized_release_export_pass"] is True
             and export["archive"]["sha256"] == SANITIZED_ARCHIVE
             and export["archive"]["bytes"] == SANITIZED_BYTES
             and export["original"]["archive_sha256"] == ORIGINAL_ARCHIVE
             and export["original"]["final_release_tree_digest"] == TREE_DIGEST
             and seal["invariants"]["pdf_sha256"] == PDF_SHA
             and seal["invariants"]["final_release_tree_digest"] == TREE_DIGEST
             and seal["invariants"]["archive_sha256"] == ORIGINAL_ARCHIVE)

    exporter = load_exporter()
    manifest = json.loads((REPO / MANIFEST_REL).read_text())
    stream = exporter.build_sanitized_archive(manifest)
    stream_ok = sha256_bytes(stream) == SANITIZED_ARCHIVE and len(stream) == SANITIZED_BYTES

    pairs, mtime_zero, uid_zero, meta_clean = restore(stream)
    by_path = dict(pairs)
    names = [name for name, _ in pairs]
    names_sorted = names == sorted(names)
    bad_names = [name for name in names
                 if name.startswith("/") or ".." in Path(name).parts
                 or EXCLUDE_DIRS & set(Path(name).parts)]

    expected = {e["path"]: e["sha256"] for e in manifest["entries"]}
    sanitized_shas = export["members"]["sanitized_sha256"]
    unchanged = sanitized = 0
    unchanged_ok = sanitized_sha_ok = syntax_ok = True
    for rel, old_sha in expected.items():
        data = by_path.get(rel)
        if data is None:
            unchanged_ok = False
            continue
        if rel in EXPECTED_FILES:
            sanitized += 1
            want = (REPO / rel).read_bytes().replace(ROOT_BYTES, PLACEHOLDER)
            if data != want or sanitized_shas.get(rel) != sha256_bytes(data):
                sanitized_sha_ok = False
            try:
                text = data.decode("utf-8")
                if rel.endswith(".py"):
                    ast.parse(text)
                else:
                    json.loads(text)
            except Exception:
                syntax_ok = False
        else:
            unchanged += 1
            if sha256_bytes(data) != old_sha or sha256_bytes(data) != sha256_file(REPO / rel):
                unchanged_ok = False
    restore_ok = (len(by_path) == len(expected) == 422 and unchanged == 418 and sanitized == 4
                  and unchanged_ok and sanitized_sha_ok and syntax_ok
                  and names_sorted and not bad_names and mtime_zero and uid_zero and meta_clean)

    totals = {"absolute_paths": 0, "secrets": 0, "private_ips": 0, "root_prefix_hits": 0}
    for rel in EXPECTED_FILES:
        data = by_path[rel]
        text = data.decode("utf-8", errors="replace")
        totals["absolute_paths"] += len(ABS.findall(text))
        totals["secrets"] += sum(len(p.findall(text)) for p in SECRETS)
        totals["private_ips"] += len(PRIVATE_IP.findall(text))
        totals["root_prefix_hits"] += data.count(ROOT_BYTES)
    compliance_clean = not any(totals.values())

    after = snapshot()
    digest_after = tree_digest(after)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    snapshot_ok = changed == [] and digest_before == digest_after and len(before) == len(after)

    payload = {
        "schema": "genrec.issue894.sanitized_tarball_restore/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "constraints": {"training_started": False, "modified_existing_files": False,
                        "tarball_written": False},
        "upstream": {"pdf_sha256": PDF_SHA, "final_release_tree_digest": TREE_DIGEST,
                     "original_archive_sha256": ORIGINAL_ARCHIVE,
                     "sanitized_archive_sha256": SANITIZED_ARCHIVE,
                     "sanitized_archive_bytes": SANITIZED_BYTES, "match": c1_ok},
        "issue893_reverify": {
            "command": ("python3 -m pytest -q -p no:cacheprovider "
                        "results/research/issue893/test_sanitized_release_export.py"),
            "exit_code": proc.returncode,
            "passed_6": "6 passed" in proc.stdout,
            "output_tail": proc.stdout.strip().splitlines()[-3:],
            "log": "results/research/issue894/PYTEST_893_REVERIFY.log",
            "report": {"path": EXPORT_REL, "sha256": before[EXPORT_REL],
                       "sanitized_release_export_pass": export["sanitized_release_export_pass"]},
            "sanitized_archive_sha256": SANITIZED_ARCHIVE,
            "sanitized_archive_bytes": SANITIZED_BYTES,
        },
        "sanitized_archive": {"sha256": sha256_bytes(stream), "bytes": len(stream),
                              "rebuild_matches": stream_ok},
        "restore": {"extracted_members": len(by_path), "sha_match_worktree": unchanged,
                    "sanitized_members": sanitized, "names_sorted": names_sorted,
                    "metadata_clean": bool(mtime_zero and uid_zero and meta_clean),
                    "member_name_violations": bad_names,
                    "unchanged_ok": unchanged_ok, "sanitized_sha_match": sanitized_sha_ok,
                    "sanitized_syntax_ok": syntax_ok,
                    "tarball_written": False},
        "compliance": {"absolute_paths": totals["absolute_paths"],
                       "secrets": totals["secrets"],
                       "private_ips": totals["private_ips"],
                       "root_prefix_hits": totals["root_prefix_hits"],
                       "clean": compliance_clean},
        "snapshot": {"files_snapshotted": len(before), "tree_digest_before": digest_before,
                     "tree_digest_after": digest_after, "changed_paths": changed},
        "sanitized_restore_pass": None,
    }
    text = json.dumps({k: v for k, v in payload.items()
                       if k != "sanitized_restore_pass"}, indent=2) + "\n"
    dirty = bool(ABS.search(text) or any(p.search(text) for p in SECRETS)
                 or PRIVATE_IP.search(text))
    ready = bool(c1_ok and stream_ok and restore_ok and compliance_clean
                 and snapshot_ok and not dirty)
    payload["sanitized_restore_pass"] = ready
    (OUT / "SANITIZED_TARBALL_RESTORE_V23.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "sanitized_restore_pass": ready,
        "issue893": {"exit": proc.returncode, "passed_6": "6 passed" in proc.stdout},
        "stream": {"sha256": sha256_bytes(stream), "bytes": len(stream), "matches": stream_ok},
        "restore": payload["restore"],
        "compliance": payload["compliance"],
        "snapshot": {"files": len(before), "changed": changed,
                     "digest_equal": digest_before == digest_after},
        "self_dirty": dirty,
    }, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
