# Issue #858 VERDICT — LaTeX appendix delivered, zero transcription error

**C1–C5 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- `LATEX_MAIN_TABLE.tex`: five motifs vs frozen baselines (3-seed means for m3/recip/ffl), Stage-1,
  base_rq (2,093), R2 163 (2,550), R2 123 (2,566); hits@10, R@10, R@5, NDCG@10, Δhits and the
  paired win/loss column (baseline seed a for the three-seed arms).
- `LATEX_STAGE2_DIAGNOSTICS.tex`: l1_hard_er, L1/L2/L3 collision, occupancy, P/N/C, C3 gate
  (`allow`/`allow (warn)`), R2 directory and Stage4 audit id per arm.
- `LATEX_REFUTATION_MATRIX.tex`: #830/#834/#839/#849/#853 hypotheses with verdicts and evidence.
- `LATEX_FORMULA_BLOCK.tex`: the shared v23 equations (with the κ reference note), the per-motif
  calibration table and the single-operator verification table (kernel vs arm, distribution vs
  identity, Procrustes, max |Δcoord|, K≡1).
- `pytest test_latex.py` parses all four files and matches every numeric cell against
  MAIN_TABLES.json / FORMULA_PARAMS.json / VERIFY_V23.json: **4 passed**.
