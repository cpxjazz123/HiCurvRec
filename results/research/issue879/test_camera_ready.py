"""Issue #879: re-scan every checklist target and re-verify the zero-hit verdict."""
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "CAMERA_READY_CHECKLIST_V23.json").read_text())
AE = json.loads((REPO / "results/research/issue877/AE_VERIFY_REPORT.json").read_text())
MOTIF_TREES = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
AE_SCRIPTS = ["results/research/issue855/verify_reference.py",
              "results/research/issue877/ae_verify_all.py"]
PATTERNS = {
    "absolute_path": [r"/home/", r"/root/", r"/Users/", r"/mnt/", r"/tmp/", r"/fs04/",
                      r"/scratch/", r"/var/", r"/opt/", r"/etc/",
                      r"[A-Za-z]:[\\/]", r"\\\\[A-Za-z0-9._-]+\\"],
    "secret": [r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
               r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}",
               r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}"],
    "ip": [r"\b(?:\d{1,3}\.){3}\d{1,3}\b"],
}
COMPILED = {k: [re.compile(p) for p in v] for k, v in PATTERNS.items()}


def expected_targets():
    out = {}
    for tree in MOTIF_TREES:
        for path in sorted((REPO / tree).rglob("*.py")):
            if "__pycache__" not in path.parts:
                out[str(path.relative_to(REPO))] = "motif_code"
    for tree in sorted((REPO / "results/research").glob("issue*")):
        if not tree.is_dir() or not tree.name[5:].isdigit() or not 855 <= int(tree.name[5:]) <= 878:
            continue
        for suffix, kind in (("*.tex", "paper_tex"), ("*.md", "paper_md")):
            for path in sorted(tree.rglob(suffix)):
                if ".pytest_cache" in path.parts or "__pycache__" in path.parts:
                    continue
                out[str(path.relative_to(REPO))] = kind
    for rel in AE_SCRIPTS:
        out[rel] = "ae_script"
    return out


def test_verdict_and_ae():
    assert DATA["schema"] == "genrec.issue879.camera_ready/1"
    assert DATA["verdict"] == "CAMERA_READY"
    assert DATA["ae_ready"] is True == AE["ae_ready"]
    assert DATA["ae_totals"]["passed"] == AE["totals"]["passed"] == 41
    counts = DATA["scan"]["counts"]
    assert counts["absolute_path_hits"] == counts["secret_hits"] == counts["ip_hits"] == 0


def test_target_scope_matches_and_every_file_is_clean():
    expected = expected_targets()
    listed = {e["path"]: e["kind"] for e in DATA["scan"]["primary_files"]}
    assert listed == expected
    assert len(listed) == len(DATA["scan"]["primary_files"])
    assert sum(1 for k in listed.values() if k == "motif_code") == 104
    assert all(f"{t}/train_rqvae.py" in listed for t in MOTIF_TREES)
    for entry in DATA["scan"]["primary_files"]:
        path = REPO / entry["path"]
        assert path.is_file(), entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]
        text = path.read_text(errors="replace")
        for kind, patterns in COMPILED.items():
            hit = any(p.search(line) for line in text.splitlines() for p in patterns)
            assert not hit, (entry["path"], kind)
        assert entry["absolute_path_hits"] == entry["secret_hits"] == entry["ip_hits"] == []


def test_historical_json_classification():
    hist = {h["path"]: h for h in DATA["historical_json_audit"]}
    assert set(hist) == {"results/research/issue857/REPRODUCIBILITY_MANIFEST.json",
                         "results/research/issue868/REFERENCE_PROVENANCE_V23.json"}
    for h in hist.values():
        assert h["absolute_path_lines"] > 0
        assert h["classification"] == "historical_audit_only"
        assert "not runtime dependencies" in h["note"]
