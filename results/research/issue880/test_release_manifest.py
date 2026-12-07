"""Issue #880: clean release manifest re-verification and two-build determinism."""
import hashlib
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "RELEASE_MANIFEST_V23.json").read_text())
spec = importlib.util.spec_from_file_location("build_release_manifest", OUT / "build_release_manifest.py")
BUILDER = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BUILDER)


def test_two_independent_builds_are_identical():
    first = BUILDER.build()
    second = BUILDER.build()
    assert first["release_tree_digest"] == second["release_tree_digest"]
    assert first["entries"] == second["entries"]
    assert DATA["entries"] == first["entries"]
    assert DATA["release_tree_digest"] == first["release_tree_digest"]


def test_entries_sorted_unique_and_hash_exact():
    paths = [e["path"] for e in DATA["entries"]]
    assert paths == sorted(paths)
    assert len(paths) == len(set(paths)) == DATA["counts"]["files"]
    assert DATA["counts"]["bytes"] == sum(e["bytes"] for e in DATA["entries"])
    assert sum(DATA["counts"]["by_top"].values()) == DATA["counts"]["files"]
    for e in DATA["entries"]:
        path = REPO / e["path"]
        assert path.is_file(), e["path"]
        assert path.stat().st_size == e["bytes"] > 0, e["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"], e["path"]


def test_digest_recomputes_and_no_cache_or_intermediate_files():
    lines = "".join(f"{e['sha256']}  {e['path']}\n" for e in DATA["entries"])
    assert hashlib.sha256(lines.encode("utf-8")).hexdigest() == DATA["release_tree_digest"]
    for e in DATA["entries"]:
        parts = e["path"].split("/")
        assert "__pycache__" not in parts and ".pytest_cache" not in parts, e["path"]
        assert Path(e["path"]).suffix in {".py", ".tex", ".pdf", ".png", ".md", ".json"}, e["path"]
        assert not Path(e["path"]).suffix in {".aux", ".log", ".out", ".pyc"}, e["path"]


def test_required_release_artifacts_and_upstream():
    paths = {e["path"] for e in DATA["entries"]}
    required = [
        "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf",
        "results/research/issue875/PAPER_EXPERIMENTS_WITH_FIGURES.tex",
        "results/research/issue873/fig1_motif_gains.pdf",
        "results/research/issue873/fig4_external_ranking.png",
        "results/research/issue869/BASELINE_COMPARISON_V23.json",
        "results/research/issue868/REFERENCE_PROVENANCE_V23.json",
        "results/research/issue879/CAMERA_READY_CHECKLIST_V23.json",
    ]
    for p in required:
        assert p in paths, p
    for motif in ("TIGER_2018_graphwedge_geokernel_v22_rq", "TIGER_2018_graphm4_geokernel_v20_rq",
                  "TIGER_2018_graphm3_geokernel_v23_rq", "TIGER_2018_graphrecip_geokernel_v23_rq",
                  "TIGER_2018_graphffl_geokernel_v23_rq"):
        assert f"stage2_RQ-VAE/{motif}/train_rqvae.py" in paths
    assert DATA["upstream"] == {"ae_ready": True, "camera_ready": True}
