"""Issue #893: sanitized release export — 892 re-verification, in-memory sanitization, zero tamper.

Read-only: re-runs the issue892 suite and rebuilds the sanitized stream in memory; writes nothing.
"""
import ast
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
REPORT = json.loads((OUT / "SANITIZED_RELEASE_EXPORT_V23.json").read_text())
REPORT_TEXT = (OUT / "SANITIZED_RELEASE_EXPORT_V23.json").read_text()
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ORIGINAL_ARCHIVE = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
SNAPSHOT_FILES = 699
SNAPSHOT_DIGEST = "8f9c3671c947a5c13b162767d0adb872353f2df31521f7b1dc265a4e97c24276"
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
    for n in range(855, 893):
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
    spec = importlib.util.spec_from_file_location("sanitize_release_export",
                                                  OUT / "sanitize_release_export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identity_and_zero_tamper():
    assert REPORT["schema"] == "genrec.issue893.sanitized_release_export/1"
    assert REPORT["sanitized_release_export_pass"] is True
    assert REPORT["constraints"] == {"training_started": False, "modified_existing_files": False,
                                     "tarball_written": False}
    live = snapshot()
    assert len(live) == SNAPSHOT_FILES
    assert tree_digest(live) == SNAPSHOT_DIGEST
    snap = REPORT["snapshot"]
    assert snap["files_snapshotted"] == SNAPSHOT_FILES
    assert snap["tree_digest_before"] == snap["tree_digest_after"] == SNAPSHOT_DIGEST
    assert snap["changed_paths"] == []


def test_issue892_reverify_live_and_recorded():
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONDONTWRITEBYTECODE": "1",
           "HOME": str(Path.home())}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "results/research/issue892/test_idempotency_seal.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=600, env=env)
    assert proc.returncode == 0, proc.stdout[-1500:]
    assert "5 passed" in proc.stdout
    rv = REPORT["issue892_reverify"]
    assert rv["exit_code"] == 0 and rv["passed_5"] is True
    seal = json.loads(P("results/research/issue892/AE_IDEMPOTENCY_SEAL_V23.json").read_text())
    assert seal["idempotency_seal_pass"] is True
    assert rv["seal"]["sha256"] == sha256_bytes(
        P("results/research/issue892/AE_IDEMPOTENCY_SEAL_V23.json").read_bytes())
    assert seal["invariants"] == rv["seal"]["invariants"]
    assert seal["invariants"]["pdf_sha256"] == PDF_SHA
    assert seal["invariants"]["final_release_tree_digest"] == TREE_DIGEST
    assert seal["invariants"]["archive_sha256"] == ORIGINAL_ARCHIVE
    assert REPORT["original"]["archive_sha256"] == ORIGINAL_ARCHIVE
    assert REPORT["original"]["files"] == 422
    assert REPORT["original"]["final_release_tree_digest"] == TREE_DIGEST


def test_sanitized_stream_deterministic_and_metadata():
    module = load_exporter()
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    first = module.build_sanitized_archive(manifest)
    second = module.build_sanitized_archive(manifest)
    assert first == second
    arch = REPORT["archive"]
    assert sha256_bytes(first) == arch["sha256"] == arch["second_build_sha256"]
    assert len(first) == arch["bytes"]
    assert arch["deterministic"] is True and arch["tarball_written"] is False
    assert first != module.original_archive(manifest)
    pairs, mtime_zero, uid_zero, meta_clean = module.restore(first)
    assert mtime_zero and uid_zero and meta_clean
    assert len(pairs) == 422
    assert REPORT["restore"]["extracted_files"] == 422
    assert REPORT["restore"]["names_sorted"] is True


def test_418_unchanged_and_4_sanitized():
    module = load_exporter()
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    stream = module.build_sanitized_archive(manifest)
    pairs, _, _, _ = module.restore(stream)
    by_path = {name: data for name, data in pairs}
    root = str(REPO).encode()
    expected = {e["path"]: e["sha256"] for e in manifest["entries"]}
    assert len(by_path) == len(expected) == 422
    unchanged, sanitized = 0, 0
    for rel, old_sha in expected.items():
        data = by_path[rel]
        if rel in EXPECTED_FILES:
            sanitized += 1
            original = P(rel).read_bytes()
            assert data == original.replace(root, PLACEHOLDER), rel
            assert data != original, rel
            assert sha256_bytes(data) == REPORT["members"]["sanitized_sha256"][rel], rel
            if rel.endswith(".py"):
                ast.parse(data.decode("utf-8"))
            else:
                json.loads(data.decode("utf-8"))
            assert old_sha != sha256_bytes(data), rel
        else:
            unchanged += 1
            assert sha256_bytes(data) == old_sha, rel
    assert unchanged == 418 and sanitized == 4
    assert REPORT["members"]["total"] == 422
    assert REPORT["members"]["unchanged"] == 418
    assert REPORT["members"]["sanitized"] == 4


def test_sanitization_detection_and_compliance():
    module = load_exporter()
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    detected = module.detect_absolute_prefix(manifest)
    assert detected == EXPECTED_FILES
    assert sum(detected.values()) == 67
    assert REPORT["sanitization"]["total_occurrences"] == 67
    assert {f["path"]: f["occurrences"] for f in REPORT["sanitization"]["detected_files"]} == EXPECTED_FILES

    stream = module.build_sanitized_archive(manifest)
    pairs, _, _, _ = module.restore(stream)
    root = str(REPO).encode()
    absp = secrets = private = root_hits = 0
    for name, data in pairs:
        assert not name.startswith("/") and ".." not in Path(name).parts
        assert not (EXCLUDE_DIRS & set(Path(name).parts))
        text = data.decode("utf-8", errors="replace")
        absp += len(ABS.findall(text))
        secrets += sum(len(p.findall(text)) for p in SECRETS)
        private += len(PRIVATE_IP.findall(text))
        root_hits += data.count(root)
    assert (absp, secrets, private, root_hits) == (0, 0, 0, 0)
    assert REPORT["compliance"] == {
        "absolute_paths": 0, "secrets": 0, "private_ips": 0, "root_prefix_hits": 0,
        "member_name_violations": [], "clean": True,
    }
    assert not ABS.search(REPORT_TEXT)
    assert not any(p.search(REPORT_TEXT) for p in SECRETS)


def test_no_archive_written():
    assert REPORT["archive"]["tarball_written"] is False
    archives = [p for p in OUT.rglob("*") if p.is_file() and
                (p.name.endswith(".tar") or p.name.endswith(".tar.gz") or p.name.endswith(".tgz"))]
    assert archives == []
