"""Issue #890: catalog completeness, chain runs, invariants and zero tamper."""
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
DATA = json.loads((OUT / "AE_SUITE_CATALOG_V23.json").read_text())
CLOSURE = json.loads(P("results/research/issue886/FINAL_CLOSURE_V23.json").read_text())
ENV = json.loads(P("results/research/issue889/ENV_REPRO_SPEC_V23.json").read_text())
MANIFEST = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
HANDOFF = (OUT / "AE_ONE_CLICK_HANDOFF_V23.md").read_text()
CHAIN = [("issue886", "results/research/issue886/test_final_closure.py", 4),
         ("issue887", "results/research/issue887/test_release_tag_readiness.py", 4),
         ("issue888", "results/research/issue888/test_badge_evaluation.py", 4),
         ("issue889", "results/research/issue889/test_env_repro_spec.py", 5)]
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def test_catalog_shape_and_chain():
    assert DATA["schema"] == "genrec.issue890.ae_suite_catalog/1"
    assert DATA["catalog_ready"] is True
    assert [c["issue"] for c in DATA["chain"]] == [c[0] for c in CHAIN]
    for issue, test, expected in CHAIN:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", test],
                              cwd=REPO, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, (issue, proc.stdout[-1000:])
        assert f"{expected} passed" in proc.stdout, issue
    upstream = DATA["upstream_closure"]
    assert upstream == {"suites": 19, "tests": 75, "passed": 75, "failed": 0, "skipped": 0}
    assert CLOSURE["final_closure_pass"] is True
    assert CLOSURE["totals"]["suites"] == 19 and CLOSURE["totals"]["passed"] == 75


def test_catalog_completeness_and_counts():
    paths = sorted(p for n in range(855, 890)
                   for p in (REPO / f"results/research/issue{n}").rglob("test_*.py")
                   if "__pycache__" not in p.parts)
    assert len(paths) == 29
    listed = {s["path"]: s for s in DATA["suites"]}
    assert set(listed) == {str(p.relative_to(REPO)) for p in paths}
    closure_counts = {s["issue"]: s["tests"] for s in CLOSURE["suites"]}
    for path in paths:
        rel = str(path.relative_to(REPO))
        assert listed[rel]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), rel
        assert listed[rel]["bytes"] == path.stat().st_size
        assert listed[rel]["tests"] is not None, rel
        if listed[rel]["issue"] in closure_counts:
            assert listed[rel]["tests"] == closure_counts[listed[rel]["issue"]], rel
    assert DATA["totals"]["suite_files"] == 29
    assert DATA["totals"]["tests"] == sum(s["tests"] for s in DATA["suites"]) == 116
    assert DATA["totals"]["upstream_closure_tests"] == 75


def test_invariants_and_tamper():
    inv = DATA["invariants"]
    assert inv["match"] is True
    assert inv["pdf_sha256"] == hashlib.sha256(PDF.read_bytes()).hexdigest()
    hashes = {e["path"]: hashlib.sha256((REPO / e["path"]).read_bytes()).hexdigest()
              for e in MANIFEST["entries"]}
    digest = hashlib.sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode()).hexdigest()
    assert inv["final_release_tree_digest"] == digest
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", P("results/research/issue885/verify_release_tarball_final.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert inv["archive_sha256"] == hashlib.sha256(mod.build_archive(MANIFEST)).hexdigest()
    assert inv["pdf_sha256"] == ENV["invariants"]["pdf_sha256"]
    assert inv["final_release_tree_digest"] == ENV["invariants"]["final_release_tree_digest"]
    assert ENV["env_spec_ready"] is True
    assert DATA["tamper"]["changed_paths"] == []


def test_handoff_markdown():
    assert "One-click read-only verification" in HANDOFF
    for _, test, _ in CHAIN:
        assert test in HANDOFF
    for s in DATA["suites"]:
        assert s["path"] in HANDOFF
    assert "29 suites / 116 tests" in HANDOFF or "**29 suites / 116 tests**" in HANDOFF
    for line in HANDOFF.splitlines():
        assert not ABS.search(line)
        assert not any(p.search(line) for p in SECRETS)
        assert not PRIVATE_IP.search(line)
