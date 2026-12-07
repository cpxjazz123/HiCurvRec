# Issue #864 VERDICT — compilable appendix bundle delivered

**C1–C2 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- APPENDIX_BUNDLE_V23.tex: a standalone `article` (amsmath, amssymb, booktabs, geometry) with
  Method / Main Results / Stage2 Diagnostics / Pareto–Alignment / Reproducibility sections and an
  Appendix; the four source tables (main, Stage2, formula+verification, complete refutations) are
  embedded verbatim and cross-referenced by \ref.
- Compilation: two pdflatex passes return 0, 4 pages, 301,969 bytes, no undefined references.
- test_appendix_bundle.py: unique labels, all refs resolved, balanced braces/environments/math,
  verbatim source inclusion, and a real compile: **4 passed**.
