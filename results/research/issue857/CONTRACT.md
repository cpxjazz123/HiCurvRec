# Issue #857 CONTRACT — PAPER_PACKAGE_V23 final data package (no training)

- issue: #857
- body sha256: b0dae66d30a3a1febf26f5025c7bd2dc00b0e6b420655e6576b0cd6bc855f155
- locked repo SHA: cf89ea3fe51fb76f439ef935180750d61ed14ac4
- INFRA_MODE: **FROZEN** (read-only summarisation; outputs only in results/research/issue857/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. MAIN_TABLES.md/json: five-motif complete comparison (baselines with 3-seed details, Stage-1 refs,
    best historical single-kernel, final v23; hits/R@10/R@5/NDCG@10/@5, deltas and win/loss,
    first-loss L1/L2/L3/full, L2|L1, L3|L2, Stage2 l1_hard_er, collisions, occupancy, P/N/C,
    base_rq 2093, R2 163 2550, R2 123 2566).
C2. FORMULA_AND_REFUTATIONS.md: v23 math definition + per-motif calibration parameters
    (c, gain, alpha, w, gate) + the #830/#834/#839/#849/#853 refutation matrix.
C3. REPRODUCIBILITY_MANIFEST.json: arm dirs, Git/target/SID/checkpoint SHAs, Stage4 audit paths,
    R2 paths; all referenced paths exist and match at the current HEAD.
