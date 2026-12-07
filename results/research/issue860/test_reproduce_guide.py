"""Issue #860: static validation of REPRODUCE_GUIDE_V23.md (read-only)."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
GUIDE = OUT / "REPRODUCE_GUIDE_V23.md"
INDEX = json.loads((REPO / "results/research/issue859/FINAL_AUDIT_INDEX.json").read_text())


def manifest():
    text = GUIDE.read_text()
    m = re.search(r"<!-- REPRODUCE-MANIFEST\s*(\{.*?\})\s*-->", text, flags=re.S)
    assert m, "manifest comment missing"
    return json.loads(m.group(1)), text


def test_manifest_paths_exist():
    data, _ = manifest()
    for arm in data["arms"].values():
        assert (REPO / "stage2_RQ-VAE" / arm / "model/model.py").exists(), arm
    for rel in data["paths"]:
        assert (REPO / rel).exists(), rel


def test_manifest_arms_match_index():
    data, _ = manifest()
    for motif, arm in data["arms"].items():
        assert INDEX["arms"][motif]["arm"] == arm
        assert INDEX["arms"][motif]["hits"] > 0


def test_guide_shas_match_index():
    _, text = manifest()
    known = set()
    for a in INDEX["arms"].values():
        known.add(a["git_sha"])
        for key in ("sid_sha256", "target_sha256", "stage3_checkpoint_sha256"):
            known.add(a[key][:12])
    shas = set(re.findall(r"\b[0-9a-f]{12}\b", text))
    assert shas, "no SHA tokens found"
    assert shas <= known, shas - known


def test_guide_parameters_and_results():
    _, text = manifest()
    for token in ("per-rank 1024", "global batch 4096", "1000 epochs", "seed 42",
                  "150 epochs", "beam 20", "collision < 0.4"):
        assert token in text, token
    for hits in ("2497", "2372", "2414", "2289", "2292"):
        assert hits in text


def test_backticked_paths_exist():
    _, text = manifest()
    for token in re.findall(r"`([^`\n]+)`", text):
        if "/" not in token or token.startswith(("http", "-")):
            continue
        if " " in token or "<" in token or ">" in token or "*" in token or token.startswith("results/research/issue8"):
            continue
        rel = token.rstrip(".,;")
        if rel.startswith(("stage2_RQ-VAE/", "results/", "tools/")):
            assert (REPO / rel).exists(), token
