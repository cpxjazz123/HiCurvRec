"""Issue #863: parse the complete refutation appendix and check it against the source JSONs."""
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
TEX = OUT / "LATEX_COMPLETE_REFUTATIONS.tex"
SUMMARY = json.loads((OUT / "COMPLETE_AUDIT_SUMMARY.json").read_text())
ISSUES = {"830": "history", "834": "history", "839": "history",
          "849": "midstream", "853": "downstream", "861": "upstream"}
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows():
    out = []
    for line in TEX.read_text().splitlines():
        if line.count("&") == 4 and not line.lstrip().startswith(("%", "Stage")):
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            out.append(cells)
    return out


def test_refutation_rows_match_sources():
    src = []
    for issue, stage in ISSUES.items():
        d = json.loads((REPO / f"results/research/issue{issue}/HYPOTHESES.json").read_text())
        for key, val in d.items():
            if isinstance(val, dict) and "result" in val:
                src.append((stage, issue, key, val["result"]))
    tex = []
    for c in rows():
        stage, issue, key, verdict, evidence = c
        issue = issue.replace("\\#", "").strip()
        key = key.replace("\\_", "_")
        verdict = verdict.replace("\\_", "_")
        assert evidence
        tex.append((stage, issue, key, verdict))
    assert len(tex) == len(src) == len(SUMMARY["refutations"]) == 29
    assert set(tex) == set(src), set(tex) ^ set(src)


def test_calibration_table_matches_summary():
    cal = SUMMARY["calibration"]
    seen = 0
    for line in TEX.read_text().splitlines():
        if "/" not in line or line.count("&") != 3:
            continue
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
        motif = cells[0]
        if motif not in MOTIFS:
            continue
        seen += 1
        spearman = float(cells[1])
        distortion = float(cells[2])
        ranks = [float(x) for x in cells[3].split("/")]
        assert abs(spearman - cal[motif]["spearman"]) <= 5e-5
        assert abs(distortion - cal[motif]["log_distortion"]) <= 5e-5
        assert len(ranks) == 4
        for got, want in zip(ranks, cal[motif]["eff_ranks"]):
            assert abs(got - want) <= 0.005
    assert seen == 5


def test_deliverable_hashes():
    assert len(SUMMARY["deliverables"]) == 99
    for d in SUMMARY["deliverables"]:
        p = REPO / d["path"]
        assert p.exists(), p
        assert sha(p) == d["sha256"], p
        assert p.stat().st_size == d["bytes"]


def test_latex_syntax():
    text = TEX.read_text()
    stripped = text.replace(r"\{", "").replace(r"\}", "")
    assert stripped.count("{") == stripped.count("}")
    assert stripped.count("$") % 2 == 0
    for block in re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", text, flags=re.S):
        assert r"\toprule" in block and r"\midrule" in block and r"\bottomrule" in block
        counts = {line.count("&") for line in block.splitlines()
                  if line.count("&") and not line.lstrip().startswith("%")}
        assert len(counts) == 1, counts
