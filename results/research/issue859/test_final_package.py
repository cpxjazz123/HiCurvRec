"""Issue #859: final index / LaTeX syntax / draft grounding checks (read-only)."""
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P857 = REPO / "results/research/issue857"
P858 = REPO / "results/research/issue858"
TEX = ["LATEX_MAIN_TABLE.tex", "LATEX_STAGE2_DIAGNOSTICS.tex",
       "LATEX_REFUTATION_MATRIX.tex", "LATEX_FORMULA_BLOCK.tex"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_index_hashes():
    idx = json.loads((OUT / "FINAL_AUDIT_INDEX.json").read_text())
    assert idx["arms"] and len(idx["arms"]) == 5
    assert len(idx["deliverables"]) >= 20
    for d in idx["deliverables"]:
        p = REPO / d["path"]
        assert p.exists(), p
        assert sha(p) == d["sha256"], p
        assert p.stat().st_size == d["bytes"]
    for arm in idx["arms"].values():
        assert arm["arm"] and arm["git_sha"] and arm["sid_sha256"] and arm["target_sha256"]


def test_latex_syntax():
    for name in TEX:
        text = (P858 / name).read_text()
        # brace balance (ignore escaped braces)
        stripped = text.replace(r"\{", "").replace(r"\}", "")
        assert stripped.count("{") == stripped.count("}"), name
        # even number of dollar signs (math mode pairing)
        assert stripped.count("$") % 2 == 0, name
        # every tabular environment: rules + consistent ampersand count
        for block in re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", text, flags=re.S):
            assert r"\toprule" in block and r"\midrule" in block and r"\bottomrule" in block, name
            counts = {line.count("&") for line in block.splitlines()
                      if "&" in line and not line.lstrip().startswith("%")}
            assert len(counts) == 1, (name, counts)


def test_draft_grounded():
    tables = json.loads((P857 / "MAIN_TABLES.json").read_text())["arms"]
    draft = (OUT / "PAPER_SECTION_DRAFT.md").read_text()
    for motif, e in tables.items():
        assert str(e["stage3"]["hits"]) in draft
        assert f"{e['stage3']['recall_at_10']:.6f}" in draft
        assert str(e["sid_sha256"]) not in draft  # the draft cites numbers, not long hashes
    for value in ("12,292", "13,600", "12.7", "69.7", "76", "93"):
        assert value in draft
    rows = [line for line in draft.splitlines() if line.startswith("|")]
    counts = {line.count("|") for line in rows}
    assert len(counts) == 1, counts
