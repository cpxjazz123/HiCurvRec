"""Issue #870: the six-source verbatim bundle, reference integrity, and two-pass pdflatex."""
import re
import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DOC = OUT / "PAPER_EXPERIMENTS_COMPLETE.tex"
TEXT = DOC.read_text()
SOURCES = [
    REPO / "results/research/issue858/LATEX_FORMULA_BLOCK.tex",
    REPO / "results/research/issue858/LATEX_MAIN_TABLE.tex",
    REPO / "results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex",
    REPO / "results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex",
    REPO / "results/research/issue865/LATEX_OVERHEAD_TABLE.tex",
    REPO / "results/research/issue869/LATEX_BASELINE_COMPARISON_TABLE.tex",
]


def test_six_sources_embedded_verbatim():
    assert TEXT.startswith("\\documentclass")
    assert "\\section{External tokenizer baselines}" in TEXT
    for src in SOURCES:
        assert src.read_text().rstrip("\n") in TEXT, src.name


def test_labels_and_refs():
    labels = re.findall(r"\\label\{([^}]+)\}", TEXT)
    refs = set(re.findall(r"\\ref\{([^}]+)\}", TEXT))
    assert len(labels) == len(set(labels)), "duplicate labels"
    assert refs <= set(labels), refs - set(labels)
    assert "tab:external-baselines" in labels
    assert "tab:external-baselines" in refs
    assert "tab:baseline-comparison" in labels  # the verbatim issue869 label is preserved
    assert "sec:external-baselines" in labels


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
                               f"-output-directory={build}", str(DOC)],
                              capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stdout[-2000:]
    pdf = build / "PAPER_EXPERIMENTS_COMPLETE.pdf"
    assert pdf.stat().st_size > 10_000
    log = (build / "PAPER_EXPERIMENTS_COMPLETE.log").read_text(errors="replace")
    assert "undefined" not in log.lower(), "undefined reference"
    aux = (build / "PAPER_EXPERIMENTS_COMPLETE.aux").read_text(errors="replace")
    label = re.search(r"\\newlabel\{tab:external-baselines\}\{\{(\d+)\}", aux)
    assert label and int(label.group(1)) > 0, "tab:external-baselines did not resolve"
