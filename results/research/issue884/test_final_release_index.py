"""Issue #884: final manifest invariants, #880 subset stability, index and leak checks."""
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
DATA = json.loads((OUT / "RELEASE_MANIFEST_V23_FINAL.json").read_text())
OLD = json.loads(P("results/research/issue880/RELEASE_MANIFEST_V23.json").read_text())
INDEX = json.loads(P("results/research/issue859/FINAL_AUDIT_INDEX.json").read_text())
TABLES = json.loads(P("results/research/issue857/MAIN_TABLES.json").read_text())
spec = importlib.util.spec_from_file_location("build_final_index", OUT / "build_final_index.py")
BUILDER = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BUILDER)
ORDER = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
         ("recip", "graphrecip"), ("ffl", "graphffl")]


def test_two_builds_and_integrity():
    first, second = BUILDER.build(), BUILDER.build()
    assert first["entries"] == second["entries"] == DATA["entries"]
    assert first["final_release_tree_digest"] == second["final_release_tree_digest"] == DATA["final_release_tree_digest"]
    paths = [e["path"] for e in DATA["entries"]]
    assert paths == sorted(paths) and len(paths) == len(set(paths)) == DATA["counts"]["files"]
    assert DATA["counts"]["bytes"] == sum(e["bytes"] for e in DATA["entries"])
    lines = "".join(f"{e['sha256']}  {e['path']}\n" for e in DATA["entries"])
    assert hashlib.sha256(lines.encode()).hexdigest() == DATA["final_release_tree_digest"]
    for e in DATA["entries"]:
        path = REPO / e["path"]
        assert path.is_file(), e["path"]
        assert path.stat().st_size == e["bytes"] > 0
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"], e["path"]
        parts = e["path"].split("/")
        assert "__pycache__" not in parts and ".pytest_cache" not in parts
        assert Path(e["path"]).suffix in {".py", ".tex", ".pdf", ".png", ".md", ".json"}


def test_issue880_subset_unchanged():
    old_map = {e["path"]: e["sha256"] for e in OLD["entries"]}
    subset = [e for e in DATA["entries"] if e["path"] in old_map]
    assert len(subset) == OLD["counts"]["files"] == 379
    assert all(e["sha256"] == old_map[e["path"]] for e in subset)
    assert BUILDER.tree_digest(subset) == OLD["release_tree_digest"] == \
        "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"
    assert DATA["previous_release"]["subset_consistent"] is True


def test_issue880_883_artifacts_listed_and_leak_free():
    paths = {e["path"] for e in DATA["entries"]}
    required = [
        "results/research/issue880/RELEASE_MANIFEST_V23.json",
        "results/research/issue880/build_release_manifest.py",
        "results/research/issue881/RELEASE_TARBALL_CHECK.json",
        "results/research/issue881/verify_release_tarball.py",
        "results/research/issue882/FINAL_SIGNOFF_V23.json",
        "results/research/issue882/test_final_signoff.py",
        "results/research/issue883/AE_VERIFY_FINAL_REPORT.json",
        "results/research/issue883/ae_verify_final.py",
        "results/research/issue883/test_ae_verify_final.py",
    ]
    for rel in required:
        assert rel in paths, rel
    patterns = [r"/home/", r"/root/", r"/Users/", r"/mnt/", r"/tmp/", r"/fs04/", r"/scratch/",
                r"[A-Za-z]:[\\/]", r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
                r"\b(?:\d{1,3}\.){3}\d{1,3}\b"]
    new_entries = [e for e in DATA["entries"]
                   if re.search(r"results/research/issue(880|881|882|883)/", e["path"])]
    assert len(new_entries) >= 30
    for e in new_entries:
        text = (REPO / e["path"]).read_text(errors="replace")
        for pattern in patterns:
            assert not re.search(pattern, text), (e["path"], pattern)


def test_issue883_suite_green_and_pdf_hash_unchanged():
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                           "results/research/issue883/test_ae_verify_final.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-1500:]
    assert "4 passed" in proc.stdout
    pdf = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"


def test_artifact_index_matches_sources():
    md = (OUT / "ARTIFACT_FINAL_INDEX.md").read_text()
    for rel in ("results/research/issue883/AE_VERIFY_FINAL_REPORT.json",
                "results/research/issue882/FINAL_SIGNOFF_V23.json",
                "results/research/issue880/RELEASE_MANIFEST_V23.json",
                "results/research/issue878/README_V23_ARTIFACT.md"):
        assert rel in md and P(rel).is_file()
    assert DATA["final_release_tree_digest"] in md
    assert f"{DATA['counts']['files']}" in md and f"{DATA['counts']['bytes']:,}" in md
    for motif, key in ORDER:
        assert f"r2:genrec/{INDEX['arms'][key]['r2']}/" in md
        assert str(TABLES["arms"][key]["stage3"]["hits"]) in md
    assert {"428", "425", "431", "432", "433"} == {INDEX["arms"][k]["r2"] for _, k in ORDER}
