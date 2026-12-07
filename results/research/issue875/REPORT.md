# Issue #875 REPORT — paper with figures (no training)

## 1. Method

`build_paper_with_figures.py` reads `issue870/PAPER_EXPERIMENTS_COMPLETE.tex`, adds
`\usepackage{graphicx}` and `\graphicspath{{../issue873/}{results/research/issue873/}}`, and embeds the
four figure environments from `issue873/FIGURES_CAPTIONS.tex` before the Stage2 diagnostics section
(fig1 + fig2), before the external-baseline section (fig3) and before `\appendix` (fig4). Each figure
keeps its `fig:` label and the body text cites it with `\ref`. The six source table blocks and the
local `\begingroup\catcode`\_=12` guard around the issue869 table are untouched.

## 2. Result

`PAPER_EXPERIMENTS_WITH_FIGURES.tex` (23,229 bytes). Two `pdflatex` passes (cwd=issue875) exit 0:
6-page PDF (399,909 bytes), 0 undefined references, no missing figure files. Aux resolves
`fig:motif-gains`=1 (p.3), `fig:level-breakdown`=2 (p.4), `fig:overhead-gain`=3 (p.4),
`fig:external-ranking`=4 (p.5).

## 3. Verification

`test_paper_with_figures.py`: **5 passed** — six source blocks verbatim + one catcode guard, four
figures embedded and present on disk, `fig:`/`tab:` label-ref pairing, brace/environment balance,
two-pass compile with resolved aux labels.
