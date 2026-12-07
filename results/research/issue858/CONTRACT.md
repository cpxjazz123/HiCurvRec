# Issue #858 CONTRACT — LaTeX appendix rendering and numeric proofreading (no training)

- issue: #858
- body sha256: d8d72d934ecd2b058872d9f81ed7fb6d9e16b58884cb906ee90c5f7b76ae94b8
- locked repo SHA: 64b93abcf91248d6444089cc3fbc524aa7f5a766
- INFRA_MODE: **FROZEN** (read-only rendering; outputs only in results/research/issue858/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4
- source of truth: results/research/issue857/{MAIN_TABLES.json,FORMULA_PARAMS.json} and
  results/research/issue855/VERIFY_V23.json

## Acceptance

C1. LATEX_MAIN_TABLE.tex: five motifs vs frozen baselines (3-seed means), Stage-1, base_rq,
    R2 163/123; hits@10, R@10, R@5, NDCG@10, Δhits, win/loss, L2|L1, L3|L2.
C2. LATEX_STAGE2_DIAGNOSTICS.tex: l1_hard_er, L1/L2/L3 collision, occupancy, P/N/C, C3 gate,
    R2 dir, Stage4 audit id.
C3. LATEX_REFUTATION_MATRIX.tex: #830/#834/#839/#849 (H1–H5)/#853 (H1–H6).
C4. LATEX_FORMULA_BLOCK.tex: v23 equations + per-motif (c, gain, alpha, w, gate) + the single-operator
    verification table.
C5. pytest parses every rendered table and matches the JSONs cell by cell (zero transcription error).
