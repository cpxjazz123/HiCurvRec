"""Issue #883: the final AE report must match JUnit, logs and the upstream sign-off."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
REPORT = json.loads((OUT / "AE_VERIFY_FINAL_REPORT.json").read_text())
AE = json.loads((REPO / "results/research/issue877/AE_VERIFY_REPORT.json").read_text())
SIGNOFF = json.loads((REPO / "results/research/issue882/FINAL_SIGNOFF_V23.json").read_text())
CHECK = json.loads((REPO / "results/research/issue876/ARTIFACT_CHECKLIST_V23.json").read_text())
EXPECTED = ["issue855", "issue857", "issue858", "issue863", "issue865", "issue868", "issue869",
            "issue872", "issue873", "issue875", "issue876", "issue878", "issue879", "issue880",
            "issue881", "issue882"]


def test_schema_and_ready():
    assert REPORT["schema"] == "genrec.issue883.ae_verify_final/1"
    assert re.fullmatch(r"[0-9a-f]{40}", REPORT["repo_sha"])
    assert REPORT["ae_final_ready"] is True
    assert [s["issue"] for s in REPORT["suites"]] == EXPECTED
    assert REPORT["upstream"] == {"ae_ready": True, "final_signoff_pass": True}
    assert AE["ae_ready"] is True and SIGNOFF["final_signoff_pass"] is True


def test_suite_counts_and_totals():
    for s in REPORT["suites"]:
        assert s["exit_code"] == 0, s["issue"]
        assert s["tests"] > 0 and s["passed"] == s["tests"], s["issue"]
        assert s["failures"] == s["errors"] == s["skipped"] == 0, s["issue"]
    totals = REPORT["totals"]
    assert totals["suites"] == 16 and totals["tests"] == totals["passed"] == 62
    assert totals["failed"] == totals["errors"] == totals["skipped"] == 0
    assert totals["tests"] == sum(s["tests"] for s in REPORT["suites"])
    assert totals["passed"] == sum(s["passed"] for s in REPORT["suites"])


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


def test_restored_pdf_keeps_checklist_valid():
    pdf = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
    assert pdf in REPORT["restored_after_suite"]
    entry = next(e for c in CHECK["components"] for e in c["entries"] if e["path"] == pdf)
    assert hashlib.sha256((REPO / pdf).read_bytes()).hexdigest() == entry["sha256"]
    assert not list(OUT.rglob("*.tar")) and not list(OUT.rglob("*.tar.gz"))
