"""Issue #886: 19-suite closure report, invariants and zero-tamper cross-check."""
import hashlib
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
DATA = json.loads((OUT / "FINAL_CLOSURE_V23.json").read_text())
MANIFEST = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
EXPECTED = ["issue855", "issue857", "issue858", "issue863", "issue865", "issue868", "issue869",
            "issue872", "issue873", "issue875", "issue876", "issue878", "issue879", "issue880",
            "issue881", "issue882", "issue883", "issue884", "issue885"]
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")


def test_schema_and_closure():
    assert DATA["schema"] == "genrec.issue886.final_closure/1"
    assert re.fullmatch(r"[0-9a-f]{40}", DATA["repo_sha"])
    assert DATA["final_closure_pass"] is True
    assert [s["issue"] for s in DATA["suites"]] == EXPECTED
    totals = DATA["totals"]
    assert totals["suites"] == 19 and totals["tests"] == totals["passed"] == 75
    assert totals["failed"] == totals["errors"] == totals["skipped"] == 0


def test_suite_counts_and_junit_logs():
    for s in DATA["suites"]:
        assert s["exit_code"] == 0, s["issue"]
        assert s["tests"] > 0 and s["passed"] == s["tests"], s["issue"]
        assert s["failures"] == s["errors"] == s["skipped"] == 0, s["issue"]
        junit = P(s["junit"])
        assert junit.is_file(), junit
        root = ET.parse(junit).getroot()
        suite = root.find("testsuite") if root.tag == "testsuites" else root
        assert int(suite.get("tests")) == s["tests"], s["issue"]
        assert int(suite.get("failures")) == 0 and int(suite.get("errors")) == 0
        log = P(s["log"])
        assert log.is_file() and log.stat().st_size > 0
        assert "passed" in log.read_text(errors="replace")
    assert DATA["totals"]["tests"] == sum(s["tests"] for s in DATA["suites"])


def test_invariants_and_no_tampering():
    before, after = DATA["invariants"]["before"], DATA["invariants"]["after"]
    assert before == after
    assert DATA["invariants"]["unchanged"] is True
    assert DATA["invariants"]["changed_paths"] == []
    assert before["pdf_sha256"] == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
    assert before["final_release_tree_digest"] == \
        "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
    assert before["archive_sha256"] == \
        "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
    assert before["release_files"] == 422
    assert "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf" in \
        DATA["invariants"]["restored_after_suite"]


def test_release_bytes_still_match_their_manifests():
    expected = {e["path"]: e["sha256"] for e in MANIFEST["entries"]}
    assert len(expected) == 422
    lines = []
    for path in sorted(expected):
        digest = hashlib.sha256((REPO / path).read_bytes()).hexdigest()
        assert digest == expected[path], path
        lines.append(f"{digest}  {path}\n")
    assert hashlib.sha256("".join(lines).encode()).hexdigest() == \
        "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
    assert hashlib.sha256(PDF.read_bytes()).hexdigest() == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", P("results/research/issue885/verify_release_tarball_final.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hashlib.sha256(mod.build_archive(MANIFEST)).hexdigest() == \
        "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
