"""Issue #870: assemble PAPER_EXPERIMENTS_COMPLETE.tex (issue867 bundle + issue869 baseline table)."""
from __future__ import annotations

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = REPO / "results/research/issue867/APPENDIX_BUNDLE_V23_FINAL.tex"
BASELINES = REPO / "results/research/issue869/LATEX_BASELINE_COMPARISON_TABLE.tex"
SOURCES = [
    REPO / "results/research/issue858/LATEX_FORMULA_BLOCK.tex",
    REPO / "results/research/issue858/LATEX_MAIN_TABLE.tex",
    REPO / "results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex",
    REPO / "results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex",
    REPO / "results/research/issue865/LATEX_OVERHEAD_TABLE.tex",
    BASELINES,
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    base = BASE.read_text()
    table = BASELINES.read_text().rstrip("\n")
    section = r"""\section{External tokenizer baselines}\label{sec:external-baselines}

Table~\ref{tab:external-baselines} places the twenty-one completed external tokenizer reproductions
and the five K\_geo v23 arms side by side under the frozen 2018 Instruments Stage3 protocol
(24{,}772 evaluation rows, 150 epochs; beam 20 and seed 42 are frozen trainer constants). Every row
is a completed generation in this repository; where the R2-archived generation differs from the
latest completed run both numbers are reported in the accompanying results bundle.

""" + "\\begingroup\\catcode`\\_=12\\relax\n" + table + "\n\\label{tab:external-baselines}\n\\endgroup\n\n"
    marker = "\\appendix"
    assert marker in base
    final = base.replace(marker, section + marker, 1)
    (OUT / "PAPER_EXPERIMENTS_COMPLETE.tex").write_text(final, encoding="utf-8")
    print(f"base       {BASE.relative_to(REPO)} sha256={sha256(BASE)}")
    print(f"baselines  {BASELINES.relative_to(REPO)} sha256={sha256(BASELINES)}")
    for src in SOURCES:
        print(f"source     {src.relative_to(REPO)} sha256={sha256(src)}")
    print(f"wrote PAPER_EXPERIMENTS_COMPLETE.tex {len(final)} bytes sha256={sha256(OUT / 'PAPER_EXPERIMENTS_COMPLETE.tex')}")


if __name__ == "__main__":
    main()
