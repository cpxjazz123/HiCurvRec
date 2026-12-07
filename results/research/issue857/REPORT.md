# Issue #857 REPORT — PAPER_PACKAGE_V23

## 1. Inputs (read-only)

Frozen evidence from #828/#836/#840/#844/#848 (Stage2 metrics + Stage3 analyses), #849/#853
(diagnosis/refutations), #855 (single-operator verification and ledger cross-check). No computation
beyond re-reading these artifacts.

## 2. Outputs

- `MAIN_TABLES.json/md`: four tables —
  A final results vs baseline / Stage-1 / best historical single kernel;
  B paired win/loss on the same 24,772 rows (baseline seed detail, Stage-1, best historical,
  base_rq, R2 163, R2 123);
  C first-loss and L2|L1 / L3|L2;
  D Stage2 codebook diagnostics (l1_hard_er, collisions, occupancy, P/N/C).
- `FORMULA_AND_REFUTATIONS.md` + `FORMULA_PARAMS.json`: the single shared operator, per-motif
  calibration parameters, and the refutation matrix from issues 830/834/839/849/853.
- `REPRODUCIBILITY_MANIFEST.json`: per-arm arm directory, Git SHA, target/SID SHA, Stage3
  checkpoint SHA, Stage4 audit path and R2 path, with existence checks (`all_paths_present=true`).

## 3. Headline

wedge 2,497 (+46 vs #501 2,451); m4 2,372 (+66 vs #495 2,306); m3 2,414 (+112.67 vs #653 mean
2,301.33); recip 2,289 (+54.67 vs #719 mean 2,234.33); ffl 2,292 (+13.00 vs #700 mean 2,279.00).
All five arms were audited PASS (`archive_ready=true`) and archived to R2 428/425/431/432/433;
the 20 `model/*.py` files are byte-identical to their graphcoord baselines.

## 4. Verdict

The paper package is complete and machine-consistent at the recorded HEAD; the v23 series is
closed with the operator and alignment spaces both refuted as exhausted under the three hard
constraints.
