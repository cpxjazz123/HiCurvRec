"""Issue #864: static + compile checks for APPENDIX_BUNDLE_V23.tex (read-only)."""
import re
import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
BUNDLE = OUT / "APPENDIX_BUNDLE_V23.tex"
TEXT = BUNDLE.read_text()
SOURCES = [
    REPO / "results/research/issue858/LATEX_FORMULA_BLOCK.tex",
    REPO / "results/research/issue858/LATEX_MAIN_TABLE.tex",
    REPO / "results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex",
    REPO / "results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex",
]


def test_labels_and_refs():
    labels = re.findall(r"\\label\{([^}]+)\}", TEXT)
    refs = set(re.findall(r"\\ref\{([^}]+)\}", TEXT))
    assert len(labels) == len(set(labels)), "duplicate labels"
    assert refs <= set(labels), refs - set(labels)
    for expected in ("sec:method", "sec:results", "sec:stage2", "sec:analysis",
                     "sec:repro", "app:refutations"):
        assert expected in labels


def test_balanced_syntax():
    stripped = TEXT.replace(r"\{", "").replace(r"\}", "")
    assert stripped.count("{") == stripped.count("}")
    assert stripped.count("$") % 2 == 0
    stack = []
    for env in re.findall(r"\\(begin|end)\{([^}]+)\}", TEXT):
        kind, name = env
        if kind == "begin":
            stack.append(name)
        else:
            assert stack and stack[-1] == name, (name, stack[-3:])
            stack.pop()
    assert not stack, stack


def test_sources_embedded_verbatim():
    for src in SOURCES:
        body = src.read_text().rstrip("\n")
        assert body in TEXT, src.name


def test_compile():
    latex = shutil.which("pdflatex")
    if latex is None:
        return  # documented in the report: static checks only
    build = OUT / "build_test"
    build.mkdir(exist_ok=True)
    for _ in range(2):
        proc = subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error",
                               f"-output-directory={build}", str(BUNDLE)],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stdout[-2000:]
    assert (build / "APPENDIX_BUNDLE_V23.pdf").stat().st_size > 10_000
