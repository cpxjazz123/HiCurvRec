"""Issue #892: idempotency seal — 891 re-verification, five-builder byte identity, zero tamper.

Read-only: re-runs the issue891 suite and rebuilds #880/#884/#885 in memory; writes nothing
outside pytest's own caches.
"""
import copy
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
SEAL = json.loads((OUT / "AE_IDEMPOTENCY_SEAL_V23.json").read_text())
SEAL_TEXT = (OUT / "AE_IDEMPOTENCY_SEAL_V23.json").read_text()
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
SNAPSHOT_FILES = 678
SNAPSHOT_DIGEST = "d4a86749e68c8da010cca7218b355b3ff7c9a7e1ff9e8c08db8eed9c1426c196"
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")
SENTINEL = {"__volatile__": True}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
            out[rel] = sha256_bytes(path.read_bytes())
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


def substituted_text(recomputed: dict, committed: dict, volatile_paths) -> str:
    dup = copy.deepcopy(recomputed)
    for segments in volatile_paths:
        for concrete in expand(committed, segments):
            set_in(dup, concrete, get_in(committed, concrete))
    return json.dumps(dup, indent=2) + "\n"


def load_builder(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, P(rel))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identity_and_zero_tamper():
    assert SEAL["schema"] == "genrec.issue892.idempotency_seal/1"
    assert SEAL["idempotency_seal_pass"] is True
    assert SEAL["constraints"] == {"training_started": False, "modified_existing_files": False}
    live = snapshot()
    assert len(live) == SNAPSHOT_FILES
    assert tree_digest(live) == SNAPSHOT_DIGEST
    snap = SEAL["snapshot"]
    assert snap["files_snapshotted"] == SNAPSHOT_FILES == len(live)
    assert snap["tree_digest_before"] == snap["tree_digest_after"] == SNAPSHOT_DIGEST
    assert snap["changed_paths"] == []


def test_issue891_reverify_live_and_recorded():
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONDONTWRITEBYTECODE": "1",
           "HOME": str(Path.home())}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "results/research/issue891/test_ae_master_runner.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=600, env=env)
    assert proc.returncode == 0, proc.stdout[-1500:]
    assert "4 passed" in proc.stdout
    rv = SEAL["issue891_reverify"]
    assert rv["exit_code"] == 0 and rv["passed_4"] is True
    master = json.loads(P("results/research/issue891/AE_MASTER_RUNNER_V23.json").read_text())
    assert master["ae_master_ready"] is True
    assert master["totals"]["suites"] == 30
    assert master["totals"]["tests"] == master["totals"]["passed"] == 120
    assert master["totals"]["failed"] == master["totals"]["errors"] == master["totals"]["skipped"] == 0
    for key, expected in (("pdf_sha256", PDF_SHA), ("final_release_tree_digest", TREE_DIGEST),
                          ("archive_sha256", ARCHIVE_SHA)):
        assert master["invariants"][key] == SEAL["invariants"][key] == expected
    assert master["invariants"]["match"] is True


def test_five_builders_byte_identical_modulo_volatile():
    expected_identity = {
        "issue880_release_manifest": {"files": 379, "release_tree_digest":
                                      "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"},
        "issue884_final_index": {"files": 422, "final_release_tree_digest": TREE_DIGEST},
        "issue885_archive_stream": {"archive_sha256": ARCHIVE_SHA, "bytes": 2522123, "files": 422},
        "issue889_env_spec": {"env_spec_ready": True, "files_snapshotted": 576},
        "issue890_suite_catalog": {"catalog_ready": True, "suites": 29, "tests": 116},
    }
    assert set(SEAL["builders"]) == set(expected_identity)
    for name, spec in SEAL["builders"].items():
        assert spec["byte_identical"] is True, name
        assert spec["non_volatile_differences"] == [], name
        committed_bytes = P(spec["artifact"]).read_bytes()
        assert sha256_bytes(committed_bytes) == spec["committed_sha256"], name
        recomputed_bytes = P(spec["recompute_path"]).read_bytes()
        assert sha256_bytes(recomputed_bytes) == spec["recomputed_sha256"], name
        committed = json.loads(committed_bytes)
        recomputed = json.loads(recomputed_bytes)
        assert masked(recomputed, spec["volatile_paths"]) == masked(committed, spec["volatile_paths"]), name
        text = substituted_text(recomputed, committed, spec["volatile_paths"])
        assert text.encode("utf-8") == committed_bytes, name
        assert sha256_bytes(text.encode("utf-8")) == spec["normalized_sha256"], name
        for key, value in expected_identity[name].items():
            assert spec["identity"][key] == value, (name, key)


def test_live_rebuilds_for_880_884_885():
    b880 = load_builder("results/research/issue880/build_release_manifest.py", "seal_b880")
    p880 = b880.build()
    c880 = json.loads(P("results/research/issue880/RELEASE_MANIFEST_V23.json").read_text())
    assert p880["entries"] == c880["entries"]
    assert p880["release_tree_digest"] == c880["release_tree_digest"] == \
        "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"
    assert p880["counts"] == c880["counts"] and p880["counts"]["files"] == 379

    b884 = load_builder("results/research/issue884/build_final_index.py", "seal_b884")
    p884 = b884.build()
    c884 = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    assert p884["entries"] == c884["entries"]
    assert p884["final_release_tree_digest"] == c884["final_release_tree_digest"] == TREE_DIGEST
    assert p884["counts"] == c884["counts"] and p884["counts"]["files"] == 422
    assert p884["previous_release"] == c884["previous_release"]
    assert p884["previous_release"]["subset_consistent"] is True

    b885 = load_builder("results/research/issue885/verify_release_tarball_final.py", "seal_b885")
    stream = b885.build_archive(c884)
    assert sha256_bytes(stream) == ARCHIVE_SHA
    assert len(stream) == 2522123
    pairs, mtime_zero, uid_zero, meta_clean = b885.restore(stream)
    assert mtime_zero and uid_zero and meta_clean
    assert len(pairs) == 422
    assert b885.tree_digest(pairs) == TREE_DIGEST
    assert dict(pairs)[PDF_REL] == PDF_SHA


def test_invariants_and_leak_scan():
    inv = SEAL["invariants"]
    assert inv["pdf_sha256"] == sha256_bytes(P(PDF_REL).read_bytes()) == PDF_SHA
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    hashes = {e["path"]: sha256_bytes(P(e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256_bytes("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    assert inv["final_release_tree_digest"] == digest == TREE_DIGEST
    assert inv["archive_sha256"] == ARCHIVE_SHA
    assert inv["match"] is True
    leak = SEAL["leak_scan"]
    assert leak["clean"] is True and leak["findings"] == []
    assert len(leak["targets"]) == 14
    assert not ABS.search(SEAL_TEXT)
    assert not any(p.search(SEAL_TEXT) for p in SECRETS)
    assert not PRIVATE_IP.search(SEAL_TEXT)
    audit = SEAL["release_content_audit"]
    assert audit["archive_members"] == 422
    assert audit["member_name_violations"] == []
    assert audit["secrets_hits"] == 0 and audit["private_ip_hits"] == 0
    abs_paths = audit["preexisting_absolute_paths"]
    assert len(abs_paths) == 4
    for entry in abs_paths:
        assert entry["path"].startswith("results/research/issue")
        assert "occurrences" in entry and entry["occurrences"] >= 1
        assert "/fs04/" not in entry["path"] and "/home/" not in entry["path"]
