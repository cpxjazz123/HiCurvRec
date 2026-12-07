"""Issue #877: the AE report must match the JUnit evidence, logs and the SHA-256 checklist."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
REPORT = json.loads((OUT / "AE_VERIFY_REPORT.json").read_text())
CHECKLIST = json.loads((REPO / "results/research/issue876/ARTIFACT_CHECKLIST_V23.json").read_text())
REQUIRED = ["issue855", "issue857", "issue858", "issue863", "issue865", "issue868", "issue869",
            "issue872", "issue873", "issue875", "issue876"]


def test_schema_and_ready():
    assert REPORT["schema"] == "genrec.issue877.ae_verify/1"
    assert re.fullmatch(r"[0-9a-f]{40}", REPORT["repo_sha"])
    assert REPORT["ae_ready"] is True
    assert [s["issue"] for s in REPORT["suites"]] == REQUIRED


def test_suite_counts_and_totals():
    for s in REPORT["suites"]:
        assert s["exit_code"] == 0, s["issue"]
        assert s["tests"] > 0 and s["passed"] == s["tests"], s["issue"]
        assert s["failures"] == s["errors"] == s["skipped"] == 0, s["issue"]
    totals = REPORT["totals"]
    assert totals["suites"] == len(REQUIRED) == 11
    assert totals["failed"] == totals["errors"] == totals["skipped"] == 0
    assert totals["passed"] == totals["tests"] > 0
    for key in ("tests", "passed"):
        assert totals[key] == sum(s[key] for s in REPORT["suites"])


def test_junit_and_logs_match_report():
    for s in REPORT["suites"]:
        junit = REPO / s["junit"]
        assert junit.is_file(), junit
        root = ET.parse(junit).getroot()
        suite = root.find("testsuite") if root.tag == "testsuites" else root
        assert int(suite.get("tests")) == s["tests"], s["issue"]
        assert int(suite.get("failures")) == s["failures"] == 0
        assert int(suite.get("errors")) == s["errors"] == 0
        assert int(suite.get("skipped")) == s["skipped"] == 0
        log = REPO / s["log"]
        assert log.is_file() and log.stat().st_size > 0, s["issue"]
        assert "passed" in log.read_text(errors="replace")


def test_checklist_totals_and_restored_artifact():
    assert REPORT["artifact_checklist"]["files"] == CHECKLIST["totals"]["files"] == 287
    assert REPORT["artifact_checklist"]["bytes"] == CHECKLIST["totals"]["bytes"]
    pdf = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
    assert pdf in REPORT["restored_after_suite"]
    entry = next(e for c in CHECKLIST["components"] for e in c["entries"] if e["path"] == pdf)
    assert hashlib.sha256((REPO / pdf).read_bytes()).hexdigest() == entry["sha256"]
