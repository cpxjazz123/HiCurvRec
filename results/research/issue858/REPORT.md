# Issue #858 REPORT — LaTeX appendix rendering and numeric proofreading

## 1. Inputs

`results/research/issue857/MAIN_TABLES.json` (final results, paired win/loss, first-loss,
Stage2 diagnostics), `FORMULA_PARAMS.json` (per-motif calibration), `results/research/issue855/
VERIFY_V23.json` (single-operator verification), and each issue's C3 gate log (allow/quant/rank).

## 2. Outputs

- `LATEX_MAIN_TABLE.tex` — booktabs table* with 16 columns: baseline mean, Δ vs baseline,
  Stage-1 + Δ, base_rq + Δ, R2 163 + Δ, R2 123 + Δ, hits@10, R@10, R@5, NDCG@10, win/loss.
- `LATEX_STAGE2_DIAGNOSTICS.tex` — Stage2 codebook diagnostics plus C3 gate and R2/Stage4 ids.
- `LATEX_REFUTATION_MATRIX.tex` — 5 issues, all hypotheses, verdicts and evidence.
- `LATEX_FORMULA_BLOCK.tex` — the v23 equations, the per-motif calibration table (c, gain, alpha,
  gate, w, effective weights) and the verification table.

## 3. Numeric proofreading

`test_latex.py` parses the rendered tables (not the renderer's intermediate strings) and compares
each cell to the JSON with the display precision as tolerance (5e-7 for 6 dp, 5e-5 for 4 dp,
5e-4 for 3 dp, 0.5 for integers, exact for the occupancy triple). The refutation set is compared
as (issue, hypothesis, verdict) triples. All four tests pass.

## 4. Verdict

The appendix material is ready to paste into the paper; every number is verified against the
frozen JSON evidence at the recorded HEAD.
