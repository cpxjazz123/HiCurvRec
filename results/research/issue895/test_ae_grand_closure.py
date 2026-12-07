"""Issue #895: grand closure — 34 suites / 140 tests, four invariants, zero tamper.

Read-only: validates the recorded run, JUnit/log evidence and live invariants; does not re-run all suites.
"""
import hashlib
import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
REPORT = json.loads((OUT / "AE_GRAND_CLOSURE_V23.json").read_text())
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ORIGINAL_ARCHIVE = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
SANITIZED_ARCHIVE = "f5ea7a72a7c47807e51e9650363038169e575a280c6446d7013dc5b5cf159eec"
SANITIZED_BYTES = 2522069
SNAPSHOT_FILES = 731
SNAPSHOT_DIGEST = "2c0f483dcd290cd64b26d7c653ff7eb6699ba40335f3052d96bd65a70e0de9ec"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot() -> dict[str, str]:
    out = {}
    for n in range(855, 895):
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


def load_builder(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, P(rel))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    get = lambda key: int(suite.get(key, "0"))
    tests, failures, errors, skipped = (get(k) for k in ("tests", "failures", "errors", "skipped"))
    return {"tests": tests, "failures": failures, "errors": errors, "skipped": skipped,
            "passed": tests - failures - errors - skipped}


def test_identity_and_zero_tamper():
    assert REPORT["schema"] == "genrec.issue895.ae_grand_closure/1"
    assert REPORT["grand_closure_pass"] is True
    live = snapshot()
    assert len(live) == SNAPSHOT_FILES
    assert tree_digest(live) == SNAPSHOT_DIGEST
    tamper = REPORT["tamper"]
    assert tamper["files_snapshotted"] == SNAPSHOT_FILES
    assert tamper["changed_paths"] == []
    assert REPORT["snapshot_digest_before"] == REPORT["snapshot_digest_after"] == SNAPSHOT_DIGEST


def test_precheck_issue894():
    pre = REPORT["issue894_precheck"]
    assert pre["exit_code"] == 0 and pre["passed_5"] is True
    restore = json.loads(P("results/research/issue894/SANITIZED_TARBALL_RESTORE_V23.json").read_text())
    assert restore["sanitized_restore_pass"] is True
    assert restore["snapshot"]["tree_digest_after"] == \
        "2ae9f7dda94078b92870e2e0037c51101c01d89d151d5d47d2ec6210eaeaa8c0"


def test_all_34_suites_green_with_junit_and_logs():
    paths = sorted(str(p.relative_to(REPO)) for n in range(855, 895)
                   for p in (REPO / f"results/research/issue{n}").rglob("test_*.py")
                   if "__pycache__" not in p.parts)
    assert len(paths) == 34
    assert {s["test"] for s in REPORT["suites"]} == set(paths)
    for row in REPORT["suites"]:
        assert row["exit_code"] == 0, row["test"]
        assert row["tests"] > 0 and row["passed"] == row["tests"], row["test"]
        assert row["failures"] == row["errors"] == row["skipped"] == 0, row["test"]
        assert parse_junit(P(row["junit"])) == {
            "tests": row["tests"], "failures": row["failures"],
            "errors": row["errors"], "skipped": row["skipped"], "passed": row["passed"]}
        log = P(row["log"])
        assert log.is_file() and log.stat().st_size > 0
        assert "passed" in log.read_text(errors="replace")
    totals = REPORT["totals"]
    assert totals["suites"] == 34
    assert totals["tests"] == totals["passed"] == 140
    assert totals["failed"] == totals["errors"] == totals["skipped"] == 0
    assert totals["tests"] == sum(s["tests"] for s in REPORT["suites"])


def test_four_invariants_live():
    assert sha256_bytes(P(PDF_REL).read_bytes()) == PDF_SHA
    manifest = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
    hashes = {e["path"]: sha256_bytes(P(e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256_bytes("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    assert digest == TREE_DIGEST
    b885 = load_builder("results/research/issue885/verify_release_tarball_final.py", "closure_b885")
    assert sha256_bytes(b885.build_archive(manifest)) == ORIGINAL_ARCHIVE
    b893 = load_builder("results/research/issue893/sanitize_release_export.py", "closure_b893")
    sanitized = b893.build_sanitized_archive(manifest)
    assert sha256_bytes(sanitized) == SANITIZED_ARCHIVE
    assert len(sanitized) == SANITIZED_BYTES
    inv = REPORT["invariants"]
    assert inv == {"pdf_sha256": PDF_SHA, "final_release_tree_digest": TREE_DIGEST,
                   "original_archive_sha256": ORIGINAL_ARCHIVE,
                   "sanitized_archive_sha256": SANITIZED_ARCHIVE, "match": True}


def test_no_archive_written():
    archives = [p for p in OUT.rglob("*") if p.is_file() and
                (p.name.endswith(".tar") or p.name.endswith(".tar.gz") or p.name.endswith(".tgz"))]
    assert archives == []
