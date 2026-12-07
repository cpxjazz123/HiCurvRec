"""Issue #878: README paths exist and its numbers match the frozen evidence."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
README = (OUT / "README_V23_ARTIFACT.md").read_text()
INDEX = json.loads((REPO / "results/research/issue859/FINAL_AUDIT_INDEX.json").read_text())
TABLES = json.loads((REPO / "results/research/issue857/MAIN_TABLES.json").read_text())
AE = json.loads((REPO / "results/research/issue877/AE_VERIFY_REPORT.json").read_text())
CHECK = json.loads((REPO / "results/research/issue876/ARTIFACT_CHECKLIST_V23.json").read_text())
ORDER = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
         ("recip", "graphrecip"), ("ffl", "graphffl")]


def test_english_and_sections():
    assert not re.search(r"[\u4e00-\u9fff]", README), "README must be English"
    for heading in ("## Quick verification (1 command)", "## Paper materials map",
                    "## Five-motif frozen arms and R2 archive"):
        assert heading in README


def test_referenced_paths_exist():
    paths = re.findall(r"`([^`\n]+)`", README)
    repo_paths = [p for p in paths if p.startswith(("results/", "stage2_RQ-VAE/"))]
    assert len(repo_paths) >= 15
    for p in repo_paths:
        assert (REPO / p).exists(), p
    assert "python3 results/research/issue877/ae_verify_all.py" in README
    assert (REPO / "results/research/issue877/ae_verify_all.py").is_file()


def test_quick_verification_numbers():
    totals = AE["totals"]
    assert AE["ae_ready"] is True
    assert f"{totals['suites']} suites / {totals['passed']} passed" in README
    assert "`AE_READY = true`" in README
    assert f"`{CHECK['totals']['files']}`-file" in README
    assert f"{CHECK['totals']['bytes']:,}-byte" in README
    assert "results/research/issue876/ARTIFACT_CHECKLIST_V23.json" in README


def test_five_arm_table_matches_frozen_index():
    rows = {}
    for line in README.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] in dict(ORDER):
            assert len(cells) == 6, line
            rows[cells[0]] = cells
    assert set(rows) == set(dict(ORDER))
    for motif, key in ORDER:
        arm, sha, hits, recall, r2 = rows[motif][1:]
        entry = INDEX["arms"][key]
        stage3 = TABLES["arms"][key]["stage3"]
        assert arm == f"`stage2_RQ-VAE/{entry['arm']}`"
        assert sha == f"`{entry['git_sha']}`"
        assert int(hits) == entry["hits"] == stage3["hits"]
        assert float(recall) == round(stage3["recall_at_10"], 4)
        assert r2 == f"`r2:genrec/{entry['r2']}/`"
        assert (REPO / f"stage2_RQ-VAE/{entry['arm']}").is_dir()
    assert {INDEX["arms"][k]["r2"] for _, k in ORDER} == {"428", "425", "431", "432", "433"}
    mean = sum(TABLES["arms"][k]["stage3"]["hits"] for _, k in ORDER) / len(ORDER)
    best = max(TABLES["arms"][k]["stage3"]["hits"] for _, k in ORDER)
    assert f"{mean:,.2f}" in README and f"{best:,}" in README
