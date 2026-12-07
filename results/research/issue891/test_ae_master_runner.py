"""Issue #891: master runner report, 30-suite completeness, invariants and zero tamper."""
import hashlib
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
DATA = json.loads((OUT / "AE_MASTER_RUNNER_V23.json").read_text())
MANIFEST = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
PDF_REL = "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def test_ready_and_precheck():
    assert DATA["schema"] == "genrec.issue891.ae_master_runner/1"
    assert DATA["ae_master_ready"] is True
    assert DATA["issue890_precheck"]["exit_code"] == 0
    assert DATA["issue890_precheck"]["passed_4"] is True
    totals = DATA["totals"]
    assert totals["suites"] == 30 and totals["tests"] == totals["passed"] == 120
    assert totals["failed"] == totals["errors"] == totals["skipped"] == 0


def test_all_30_suites_are_listed_and_green():
    paths = sorted(p for n in range(855, 891)
                   for p in (REPO / f"results/research/issue{n}").rglob("test_*.py")
                   if "__pycache__" not in p.parts)
    assert len(paths) == 30
    assert {s["test"] for s in DATA["suites"]} == {str(p.relative_to(REPO)) for p in paths}
    for s in DATA["suites"]:
        assert s["exit_code"] == 0, s["test"]
        assert s["tests"] > 0 and s["passed"] == s["tests"], s["test"]
        assert s["failures"] == s["errors"] == s["skipped"] == 0, s["test"]
        junit = P(s["junit"])
        assert junit.is_file(), junit
        root = ET.parse(junit).getroot()
        suite = root.find("testsuite") if root.tag == "testsuites" else root
        assert int(suite.get("tests")) == s["tests"], s["test"]
        log = P(s["log"])
        assert log.is_file() and log.stat().st_size > 0
        assert "passed" in log.read_text(errors="replace")
    assert DATA["totals"]["tests"] == sum(s["tests"] for s in DATA["suites"])


def test_invariants_and_restoration():
    inv = DATA["invariants"]
    assert inv["match"] is True
    assert inv["pdf_sha256"] == hashlib.sha256(PDF.read_bytes()).hexdigest() == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
    hashes = {e["path"]: hashlib.sha256((REPO / e["path"]).read_bytes()).hexdigest()
              for e in MANIFEST["entries"]}
    digest = hashlib.sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode()).hexdigest()
    assert inv["final_release_tree_digest"] == digest == \
        "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", P("results/research/issue885/verify_release_tarball_final.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert inv["archive_sha256"] == hashlib.sha256(mod.build_archive(MANIFEST)).hexdigest() == \
        "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
    assert PDF_REL in DATA["restored_files"]
    assert DATA["tamper"]["changed_paths"] == []
    assert DATA["tamper"]["files_snapshotted"] > 0


def test_markdown_is_clean():
    text = (OUT / "AE_MASTER_RUNNER_V23.md").read_text()
    for s in DATA["suites"]:
        assert s["test"] in text
    for line in text.splitlines():
        assert not ABS.search(line)
        assert not any(p.search(line) for p in SECRETS)
        assert not PRIVATE_IP.search(line)
