"""Issue #875: six-source tables + four figures + two-pass pdflatex."""
import re
import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DOC = OUT / "PAPER_EXPERIMENTS_WITH_FIGURES.tex"
TEXT = DOC.read_text()
SOURCES = [
    REPO / "results/research/issue858/LATEX_FORMULA_BLOCK.tex",
    REPO / "results/research/issue858/LATEX_MAIN_TABLE.tex",
    REPO / "results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex",
    REPO / "results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex",
    REPO / "results/research/issue865/LATEX_OVERHEAD_TABLE.tex",
    REPO / "results/research/issue869/LATEX_BASELINE_COMPARISON_TABLE.tex",
]
FIGS = ["fig1_motif_gains", "fig2_level_breakdown", "fig3_overhead_vs_gain", "fig4_external_ranking"]


def test_six_source_tables_verbatim():
    for src in SOURCES:
        assert src.read_text().rstrip("\n") in TEXT, src.name
    assert TEXT.count("\\begingroup\\catcode`\\_=12\\relax") == 1


def test_four_figures_embedded_and_exist():
    assert TEXT.count("\\includegraphics") == 4
    for name in FIGS:
        assert f"{name}.pdf" in TEXT, name
        assert (OUT.parent / "issue873" / f"{name}.pdf").stat().st_size > 2_000
    assert "\\usepackage{graphicx}" in TEXT
    assert "\\graphicspath" in TEXT


def test_labels_and_refs():
    labels = re.findall(r"\\label\{([^}]+)\}", TEXT)
    refs = re.findall(r"\\ref\{([^}]+)\}", TEXT)
    assert len(labels) == len(set(labels)), "duplicate labels"
    assert set(refs) <= set(labels), set(refs) - set(labels)
    fig_labels = [x for x in labels if x.startswith("fig:")]
    fig_refs = [x for x in refs if x.startswith("fig:")]
    assert len(fig_labels) == 4 == len(set(fig_labels)) == len(fig_refs)
    assert set(fig_refs) == set(fig_labels)
    tab_labels = {x for x in labels if x.startswith("tab:")}
    assert {x for x in refs if x.startswith("tab:")} <= tab_labels
    assert "tab:external-baselines" in tab_labels


def test_balanced_syntax():
    stripped = TEXT.replace(r"\{", "").replace(r"\}", "")
    assert stripped.count("{") == stripped.count("}")
    assert stripped.count("$") % 2 == 0
    stack = []
    for kind, name in re.findall(r"\\(begin|end)\{([^}]+)\}", TEXT):
        if kind == "begin":
            stack.append(name)
        else:
            assert stack and stack[-1] == name, (name, stack[-3:])
            stack.pop()
    assert not stack, stack
    assert TEXT.count("\\documentclass") == 1
    assert TEXT.count("\\begin{document}") == 1
    assert TEXT.rstrip().endswith("\\end{document}")


def test_two_pass_pdflatex():
    latex = shutil.which("pdflatex")
    assert latex is not None, "pdflatex not installed"
    build = OUT / "build_test"
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir()
    for _ in range(2):
        proc = subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error",
                               f"-output-directory={build}", DOC.name],
                              capture_output=True, text=True, timeout=180, cwd=OUT)
        assert proc.returncode == 0, proc.stdout[-2000:]
    pdf = build / "PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
    assert pdf.stat().st_size > 10_000
    log = (build / "PAPER_EXPERIMENTS_WITH_FIGURES.log").read_text(errors="replace")
    assert "undefined" not in log.lower(), "undefined reference"
    assert "not found" not in log.lower()
    aux = (build / "PAPER_EXPERIMENTS_WITH_FIGURES.aux").read_text(errors="replace")
    for name in FIGS:
        label = {"fig1_motif_gains": "fig:motif-gains", "fig2_level_breakdown": "fig:level-breakdown",
                 "fig3_overhead_vs_gain": "fig:overhead-gain", "fig4_external_ranking": "fig:external-ranking"}[name]
        m = re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{(\d+)\}", aux)
        assert m and int(m.group(1)) > 0, label
