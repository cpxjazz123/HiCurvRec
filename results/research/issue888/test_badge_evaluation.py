"""Issue #888: ACM AE badge matrix, evidence hashes, citation and zero-tamper checks."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
DATA = json.loads((OUT / "AE_BADGE_EVALUATION_V23.json").read_text())
MANIFEST = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
CFF = OUT / "CITATION_V23.cff"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def test_badges_and_selfcheck():
    assert DATA["schema"] == "genrec.issue888.ae_badge_evaluation/1"
    assert DATA["ae_badges_ready"] is True
    assert [b["badge"] for b in DATA["badges"]] == ["Available", "Functional", "Reusable"]
    assert all(b["status"] == "PASS" for b in DATA["badges"])
    sc = DATA["issue887_selfcheck"]
    assert sc["exit_code"] == 0 and sc["passed_4"] is True
    assert any("4 passed" in line for line in sc["output_tail"])


def test_invariants_and_evidence_hashes():
    inv = DATA["invariants"]
    assert inv["match"] is True
    assert inv["pdf_sha256"] == hashlib.sha256(PDF.read_bytes()).hexdigest() == PDF_SHA
    hashes = {e["path"]: hashlib.sha256((REPO / e["path"]).read_bytes()).hexdigest()
              for e in MANIFEST["entries"]}
    digest = hashlib.sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode()).hexdigest()
    assert inv["final_release_tree_digest"] == digest == TREE_DIGEST
    assert inv["release_files"] == 422
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", P("results/research/issue885/verify_release_tarball_final.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hashlib.sha256(mod.build_archive(MANIFEST)).hexdigest() == inv["archive_sha256"] == ARCHIVE_SHA
    for badge in DATA["badges"]:
        for e in badge["evidence"]:
            path = REPO / e["path"]
            assert path.is_file() and path.stat().st_size == e["bytes"] > 0
            assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"]


def test_badge_checks_match_sources():
    closure = json.loads(P("results/research/issue886/FINAL_CLOSURE_V23.json").read_text())
    ae16 = json.loads(P("results/research/issue883/AE_VERIFY_FINAL_REPORT.json").read_text())
    readiness = json.loads(P("results/research/issue887/RELEASE_TAG_READINESS_V23.json").read_text())
    archive = json.loads(P("results/research/issue885/RELEASE_TARBALL_CHECK_FINAL.json").read_text())
    checks = {b["badge"]: b["checks"] for b in DATA["badges"]}
    assert checks["Available"]["manifest_files"] == 422
    assert checks["Available"]["manifest_digest"] == TREE_DIGEST
    assert checks["Available"]["archive_verdict"] == "DETERMINISTIC_MATCH"
    assert checks["Available"]["archive_restored"] == 422
    assert checks["Functional"] == {"closure_suites": closure["totals"]["suites"],
                                    "closure_tests": closure["totals"]["tests"],
                                    "closure_passed": closure["totals"]["passed"],
                                    "closure_failed": closure["totals"]["failed"],
                                    "closure_skipped": closure["totals"]["skipped"],
                                    "ae16_suites": ae16["totals"]["suites"],
                                    "ae16_passed": ae16["totals"]["passed"],
                                    "release_tag_ready": readiness["release_tag_ready"]}
    assert closure["final_closure_pass"] is True and ae16["ae_final_ready"] is True
    assert checks["Reusable"]["archive_deterministic"] == archive["archive"]["deterministic"] is True
    assert checks["Reusable"]["citation_clean"] is True


def test_citation_and_zero_tamper():
    text = CFF.read_text()
    parsed = yaml.safe_load(text)
    for key in ("cff-version", "title", "type", "authors", "version", "date-released", "repository-code"):
        assert key in parsed, key
    assert parsed["repository-code"] == "https://github.com/cpxjazz123/HiCurvRec"
    assert parsed["type"] == "software"
    for line in text.splitlines():
        assert not ABS.search(line)
        assert not any(p.search(line) for p in SECRETS)
        assert not PRIVATE_IP.search(line)
    assert DATA["citation"]["sha256"] == hashlib.sha256(CFF.read_bytes()).hexdigest()
    assert DATA["tamper"]["files_snapshotted"] > 0
    assert DATA["tamper"]["changed_paths"] == []
