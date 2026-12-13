Issue #1162 audit fixes complete without training.

- D1: final target identity/report/status/source hashes and the tracked target
  `.npz` agree; `FINAL_AUDIT.json` records base head `eff9f690d7`.
- D2: `export_check.py` discovers `v61_export.py`, normalizes
  `assert_frozen_l1`/`assert_frozen_l12`, and raises for a v61 tree without an
  adapter; no plain `get_indices` fallback.
- D3: `pytest_v61.log` (77 passed) and `pytest_stage2_identity.log` (14 passed)
  are tracked; `MODULE_CHECKS.json` hashes are current.
- D4: full 3-column zero-flow SID `array_equal` test passes.
- D5: host asset tests are `skipif`-guarded.
- D6: signed weights pass Pearson `0.05196849` and Spearman `0.05125920 <= 0.3`.
- D7: anti-idle metrics recorded (`rel=0.08148059`, `moved=0.15924209`,
  `lambda_max=2.0`, `lambda2=2.0`).
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
