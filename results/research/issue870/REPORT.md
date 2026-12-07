# Issue #870 REPORT — PAPER_EXPERIMENTS_COMPLETE (no training)

## 1. Method

`build_complete_paper.py` reads the frozen `issue867/APPENDIX_BUNDLE_V23_FINAL.tex` and inserts, before
`\appendix`, an `External tokenizer baselines` section. The section embeds
`issue869/LATEX_BASELINE_COMPARISON_TABLE.tex` verbatim (SHA-256 `100031fd…`) inside a
`\begingroup\catcode`\_=12\relax … \endgroup` scope: the issue869 table prints `base_rq` unescaped,
which is a LaTeX subscript error in text mode, and the local catcode keeps the embedded bytes
verbatim while making the document compile. An alias `\label{tab:external-baselines}` immediately
after the table environment resolves to the same table number as the embedded
`\label{tab:baseline-comparison}`; the section text cites `\ref{tab:external-baselines}`.

## 2. Result

`PAPER_EXPERIMENTS_COMPLETE.tex` (21,053 bytes) contains all six source blocks verbatim:
issue858 formula/main/Stage2 tables, issue863 complete refutations, issue865 overhead tables and
issue869 external-baseline table. Two `pdflatex` passes exit 0, produce a 5-page PDF (342,955 bytes)
with no `undefined` reference; the aux records `tab:external-baselines = table 7` (same number as
`tab:baseline-comparison`).

## 3. Verification

`test_complete_paper.py`: 4 passed — six-source containment, label/ref integrity (including
`tab:external-baselines`), brace/environment balance, and two-pass `pdflatex` with a resolved aux
label. No training; no edits to any code tree or issue855..869 file.
