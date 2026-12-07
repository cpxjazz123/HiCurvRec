"""Issue #857 read-only acceptance test for PAPER_PACKAGE_V23."""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
T = json.loads((OUT / "MAIN_TABLES.json").read_text())
M = json.loads((OUT / "REPRODUCIBILITY_MANIFEST.json").read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_tables_and_formula_present():
    assert (OUT / "MAIN_TABLES.md").exists()
    assert (OUT / "FORMULA_AND_REFUTATIONS.md").exists()
    assert (OUT / "FORMULA_PARAMS.json").exists()
    for motif in ("graphwedge", "graphm4", "graphm3", "graphrecip", "graphffl"):
        assert motif in T["arms"]
        a = T["arms"][motif]
        assert a["stage3"]["hits"] > 0
        assert a["stage2"]["l1_hard_er"] > 0
        assert a["baseline"]["delta_hits"]


def test_manifest_paths_and_hashes():
    assert M["all_paths_present"] is True
    for motif, arm in M["arms"].items():
        assert Path(arm["target_path"]).exists()
        if str(arm["target_path"]).startswith("/fs04"):
            assert sha(arm["target_path"]) == arm["target_sha256"]
        sid = REPO / arm["sid_path"]
        assert sid.exists() and sha(sid) == arm["sid_sha256"]
