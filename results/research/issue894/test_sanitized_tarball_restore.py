"""Issue #894: sanitized tarball restore — 422/422 members, 418 original hashes, zero tamper.

Read-only: re-runs the issue893 suite, rebuilds the sanitized stream in memory and restores it.
"""
import ast
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
REPORT = json.loads((OUT / "SANITIZED_TARBALL_RESTORE_V23.json").read_text())
REPORT_TEXT = (OUT / "SANITIZED_TARBALL_RESTORE_V23.json").read_text()
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ORIGINAL_ARCHIVE = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
SANITIZED_ARCHIVE = "f5ea7a72a7c47807e51e9650363038169e575a280c6446d7013dc5b5cf159eec"
SANITIZED_BYTES = 2522069
SNAPSHOT_FILES = 715
SNAPSHOT_DIGEST = "2ae9f7dda94078b92870e2e0037c51101c01d89d151d5d47d2ec6210eaeaa8c0"
PLACEHOLDER = b"<REPO_ROOT>"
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
            out[rel] = sha256_bytes(path.read_bytes())
    return out


def tree_digest(snap: dict[str, str]) -> str:
    return sha256_bytes("".join(f"{h}  {p}\n" for p, h in sorted(snap.items())).encode())


def load_exporter():
    spec = importlib.util.spec_from_file_location(
        "restore_src_issue893", P("results/research/issue893/sanitize_release_export.py"))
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


def test_identity_and_zero_tamper():
    assert REPORT["schema"] == "genrec.issue894.sanitized_tarball_restore/1"
    assert REPORT["sanitized_restore_pass"] is True
    assert REPORT["constraints"] == {"training_started": False, "modified_existing_files": False,
                                     "tarball_written": False}
    live = snapshot()
    assert len(live) == SNAPSHOT_FILES
    assert tree_digest(live) == SNAPSHOT_DIGEST
    snap = REPORT["snapshot"]
    assert snap["files_snapshotted"] == SNAPSHOT_FILES
    assert snap["tree_digest_before"] == snap["tree_digest_after"] == SNAPSHOT_DIGEST
    assert snap["changed_paths"] == []


def test_issue893_reverify_live_and_recorded():
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONDONTWRITEBYTECODE": "1",
           "HOME": str(Path.home())}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "results/research/issue893/test_sanitized_release_export.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=600, env=env)
    assert proc.returncode == 0, proc.stdout[-1500:]
    assert "6 passed" in proc.stdout
    rv = REPORT["issue893_reverify"]
    assert rv["exit_code"] == 0 and rv["passed_6"] is True
    export = json.loads(P("results/research/issue893/SANITIZED_RELEASE_EXPORT_V23.json").read_text())
    assert export["sanitized_release_export_pass"] is True
    assert rv["report"]["sha256"] == sha256_bytes(
        P("results/research/issue893/SANITIZED_RELEASE_EXPORT_V23.json").read_bytes())
    assert export["archive"]["sha256"] == SANITIZED_ARCHIVE == rv["sanitized_archive_sha256"]
    assert export["archive"]["bytes"] == SANITIZED_BYTES == rv["sanitized_archive_bytes"]
    assert export["original"]["archive_sha256"] == ORIGINAL_ARCHIVE
    assert export["original"]["final_release_tree_digest"] == TREE_DIGEST
    seal = json.loads(P("results/research/issue892/AE_IDEMPOTENCY_SEAL_V23.json").read_text())
    assert seal["invariants"]["pdf_sha256"] == PDF_SHA
    assert seal["invariants"]["final_release_tree_digest"] == TREE_DIGEST
    assert seal["invariants"]["archive_sha256"] == ORIGINAL_ARCHIVE


def test_stream_identity_and_restore():
    exporter = load_exporter()
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    stream = exporter.build_sanitized_archive(manifest)
    assert sha256_bytes(stream) == SANITIZED_ARCHIVE
    assert len(stream) == SANITIZED_BYTES
    pairs, mtime_zero, uid_zero, meta_clean = restore(stream)
    assert len(pairs) == 422
    assert mtime_zero and uid_zero and meta_clean
    names = [name for name, _ in pairs]
    assert names == sorted(names)
    assert REPORT["restore"]["extracted_members"] == 422
    assert REPORT["restore"]["names_sorted"] is True
    assert REPORT["restore"]["metadata_clean"] is True


def test_418_worktree_hashes_and_sanitized_members():
    exporter = load_exporter()
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    stream = exporter.build_sanitized_archive(manifest)
    pairs, _, _, _ = restore(stream)
    by_path = dict(pairs)
    root = str(REPO).encode()
    export = json.loads(P("results/research/issue893/SANITIZED_RELEASE_EXPORT_V23.json").read_text())
    sanitized_shas = export["members"]["sanitized_sha256"]
    unchanged = sanitized = 0
    for entry in manifest["entries"]:
        rel = entry["path"]
        data = by_path[rel]
        if rel in EXPECTED_FILES:
            sanitized += 1
            original = P(rel).read_bytes()
            assert data == original.replace(root, PLACEHOLDER), rel
            assert sha256_bytes(data) == sanitized_shas[rel], rel
            text = data.decode("utf-8")
            if rel.endswith(".py"):
                ast.parse(text)
            else:
                json.loads(text)
        else:
            unchanged += 1
            assert sha256_bytes(data) == entry["sha256"] == sha256_bytes(P(rel).read_bytes()), rel
    assert unchanged == 418 and sanitized == 4
    assert REPORT["restore"]["sha_match_worktree"] == 418
    assert REPORT["restore"]["sanitized_members"] == 4
    assert REPORT["restore"]["sanitized_sha_match"] is True
    assert REPORT["restore"]["sanitized_syntax_ok"] is True


def test_sanitized_member_compliance_and_no_archive():
    exporter = load_exporter()
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    stream = exporter.build_sanitized_archive(manifest)
    pairs, _, _, _ = restore(stream)
    by_path = dict(pairs)
    root = str(REPO).encode()
    totals = {"absolute_paths": 0, "secrets": 0, "private_ips": 0, "root_prefix_hits": 0}
    for rel in EXPECTED_FILES:
        data = by_path[rel]
        text = data.decode("utf-8", errors="replace")
        totals["absolute_paths"] += len(ABS.findall(text))
        totals["secrets"] += sum(len(p.findall(text)) for p in SECRETS)
        totals["private_ips"] += len(PRIVATE_IP.findall(text))
        totals["root_prefix_hits"] += data.count(root)
    assert totals == {"absolute_paths": 0, "secrets": 0, "private_ips": 0, "root_prefix_hits": 0}
    assert REPORT["compliance"] == {
        "absolute_paths": 0, "secrets": 0, "private_ips": 0, "root_prefix_hits": 0, "clean": True,
    }
    assert not ABS.search(REPORT_TEXT)
    assert not any(p.search(REPORT_TEXT) for p in SECRETS)
    assert REPORT["restore"]["tarball_written"] is False
    archives = [p for p in OUT.rglob("*") if p.is_file() and
                (p.name.endswith(".tar") or p.name.endswith(".tar.gz") or p.name.endswith(".tgz"))]
    assert archives == []
