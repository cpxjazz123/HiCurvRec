# Issue #864 CONTRACT — compilable appendix bundle (no training)

- issue: #864
- body sha256: 568281287d1f188e1730f107c1b59ecef1ea468b023df5ad76baedc281f41724
- locked repo SHA: b5eb60b7fe6ee70f4c653abd935cc14777dbd97b
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue864/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. APPENDIX_BUNDLE_V23.tex: standalone article with amsmath/amssymb/booktabs, the paper prose and
    the four source tables (issue858 main/Stage2/formula, issue863 complete refutations) embedded
    verbatim, with \section/\label/\ref cross-references.
C2. test_appendix_bundle.py: labels/refs paired, braces/environments/math balanced, sources embedded
    verbatim, and a real pdflatex compile (if available).
