"""Issue #887: release readiness report, invariants and compliance re-check."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
DATA = json.loads((OUT / "RELEASE_TAG_READINESS_V23.json").read_text())
MANIFEST = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}",
    r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def test_readiness_and_selfcheck():
    assert DATA["schema"] == "genrec.issue887.release_tag_readiness/1"
    assert re.fullmatch(r"[0-9a-f]{40}", DATA["repo_sha"])
    assert DATA["release_tag_ready"] is True
    sc = DATA["issue886_selfcheck"]
    assert sc["exit_code"] == 0 and sc["passed_4"] is True
    assert any("4 passed" in line for line in sc["output_tail"])


def test_invariants_post_commit():
    before, after = DATA["invariants"]["before"], DATA["invariants"]["after"]
    assert DATA["invariants"]["match"] is True
    assert before == after
    assert after["pdf_sha256"] == hashlib.sha256(PDF.read_bytes()).hexdigest() == PDF_SHA
    hashes = {e["path"]: hashlib.sha256((REPO / e["path"]).read_bytes()).hexdigest()
              for e in MANIFEST["entries"]}
    digest = hashlib.sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode()).hexdigest()
    assert digest == after["final_release_tree_digest"] == TREE_DIGEST
    assert after["release_files"] == 422
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", P("results/research/issue885/verify_release_tarball_final.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hashlib.sha256(mod.build_archive(MANIFEST)).hexdigest() == ARCHIVE_SHA == after["archive_sha256"]


def test_compliance_scan_of_release_scope():
    compliance = DATA["compliance"]
    assert compliance["release_scope_violations"] == []
    assert compliance["other_issue_violations"] == []
    assert compliance["runtime_evidence_secret_or_ip_violations"] == []
    assert compliance["tracked_pycache"] == []
    release_paths = {e["path"] for e in MANIFEST["entries"]}
    checked = 0
    for root in [P(f"results/research/issue{n}") for n in range(880, 887)]:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            rel = str(path.relative_to(REPO))
            if rel not in release_paths:
                continue
            checked += 1
            text = path.read_text(errors="replace")
            for line in text.splitlines():
                assert not ABS.search(line), (rel, "absolute path")
                assert not any(p.search(line) for p in SECRETS), (rel, "secret")
                assert not PRIVATE_IP.search(line), (rel, "private IP")
    assert checked == compliance["release_scope_files"] > 0


def test_git_state_and_runtime_classification():
    assert DATA["git"]["dirty_tracked_in_scope"] == []
    for tree, state in DATA["git"]["motif_trees"].items():
        assert state == {"exists": True, "trainer": True, "dirty": False}, tree
    assert DATA["compliance"]["runtime_evidence_files"] > 0
    assert DATA["compliance"]["runtime_evidence_absolute_paths"]
    assert "not part of the 422-file release manifest" in \
        DATA["compliance"]["runtime_evidence_classification"]
