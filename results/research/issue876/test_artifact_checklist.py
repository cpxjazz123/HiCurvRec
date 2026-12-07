"""Issue #876: every checklist path must exist, be non-empty, and match bytes + SHA-256."""
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "ARTIFACT_CHECKLIST_V23.json").read_text())

REQUIRED_COMPONENTS = ["motif_trees", "issue855", "issue857", "issue858", "issue859", "issue860",
                       "issue861", "issue863", "issue865", "issue868", "issue869", "issue870",
                       "issue872", "issue873", "issue875"]
MOTIFS = ["TIGER_2018_graphwedge_geokernel_v22_rq", "TIGER_2018_graphm4_geokernel_v20_rq",
          "TIGER_2018_graphm3_geokernel_v23_rq", "TIGER_2018_graphrecip_geokernel_v23_rq",
          "TIGER_2018_graphffl_geokernel_v23_rq"]
REQUIRED_PATHS = [
    "results/research/issue857/MAIN_TABLES.json",
    "results/research/issue858/LATEX_MAIN_TABLE.tex",
    "results/research/issue859/PAPER_SECTION_DRAFT.md",
    "results/research/issue860/REPRODUCE_GUIDE_V23.md",
    "results/research/issue861/CALIBRATION_AUDIT.json",
    "results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex",
    "results/research/issue865/OVERHEAD_TABLE.json",
    "results/research/issue868/REFERENCE_PROVENANCE_V23.json",
    "results/research/issue869/BASELINE_COMPARISON_V23.json",
    "results/research/issue870/PAPER_EXPERIMENTS_COMPLETE.tex",
    "results/research/issue872/PLOT_DATA_V23.json",
    "results/research/issue873/FIGURE_DATA.json",
    "results/research/issue873/FIGURES_CAPTIONS.tex",
    "results/research/issue875/PAPER_EXPERIMENTS_WITH_FIGURES.tex",
    "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf",
]


def test_schema_and_components():
    assert DATA["schema"] == "genrec.issue876.artifact_checklist/1"
    assert re.fullmatch(r"[0-9a-f]{40}", DATA["repo_sha"])
    ids = [c["id"] for c in DATA["components"]]
    assert ids == REQUIRED_COMPONENTS
    for c in DATA["components"]:
        assert c["label"] and c["entries"], c["id"]


def test_every_entry_exists_and_hashes():
    seen = set()
    for c in DATA["components"]:
        for e in c["entries"]:
            path = REPO / e["path"]
            assert path.is_file(), e["path"]
            assert e["bytes"] > 0, e["path"]
            assert path.stat().st_size == e["bytes"], e["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"], e["path"]
            assert e["path"] not in seen, e["path"]
            seen.add(e["path"])
    by_id = {c["id"]: c for c in DATA["components"]}
    assert DATA["totals"]["files"] == sum(len(c["entries"]) for c in DATA["components"])
    assert DATA["totals"]["bytes"] == sum(e["bytes"] for c in DATA["components"] for e in c["entries"])
    assert len(seen) == DATA["totals"]["files"]


def test_required_artifacts_are_listed():
    all_paths = {e["path"] for c in DATA["components"] for e in c["entries"]}
    for p in REQUIRED_PATHS:
        assert p in all_paths, p
    for motif in MOTIFS:
        assert f"stage2_RQ-VAE/{motif}/train_rqvae.py" in all_paths
        assert f"stage2_RQ-VAE/{motif}/target_identity.json" in all_paths
    for name in ("fig1_motif_gains", "fig2_level_breakdown", "fig3_overhead_vs_gain",
                 "fig4_external_ranking"):
        assert f"results/research/issue873/{name}.pdf" in all_paths
        assert f"results/research/issue873/{name}.png" in all_paths


def test_markdown_lists_every_entry():
    md = (OUT / "ARTIFACT_CHECKLIST_V23.md").read_text()
    assert DATA["repo_sha"] in md
    for c in DATA["components"]:
        assert f"### {c['id']}" in md
        for e in c["entries"]:
            assert e["path"] in md
    assert "## Summary" in md
