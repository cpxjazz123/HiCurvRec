# Issue #863 CONTRACT — complete three-stage refutation appendix (no training)

- issue: #863
- body sha256: a94edbbebba10b13f91863e6269aa0f53bf5f61c05a048b9cdbe3be080624daf
- locked repo SHA: 1a874904537c8a21d12b2cfd713ffbbe680c6d57
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue863/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. LATEX_COMPLETE_REFUTATIONS.tex: merged booktabs tables for #830/#834/#839 (kernel evolution),
    #849 (midstream H1–H5), #853 (downstream H1–H6) and #861 (upstream H1–H5 + five-motif
    Spearman / log distortion / block effective ranks).
C2. COMPLETE_AUDIT_SUMMARY.json: full deliverable list and SHA-256 for issues 855/857/858/859/860/861,
    plus the refutation and calibration records; pytest parses the .tex and matches the source JSONs
    cell by cell.
