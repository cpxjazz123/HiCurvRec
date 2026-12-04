# Issue #602 run log

## Implementation
- Candidate A: `stage2_RQ-VAE/TIGER_2018_graphwedge_isocurvassign_rq`.
- New `isocurv_assign.py`: orthogonal `IsoReadout` and vectorised product
  constant-curvature cost matrix.
- `VQLayer` keeps the Euclidean residual/STE path and swaps only the assignment
  cost when `gamma > 0`; `running_scale` is momentum-updated from block norm and
  used identically at eval/export.
- Tests: 48 passed, 1 skipped for gate A; 55 passed for gate B.

## Stage2
- First A run `stage2_423f6ec7...`: final collision `0.57317`, rejected by the
  SID gate. Root cause: `running_scale` was block RMS, leaving 8-d vectors at
  norm `sqrt(8)` and saturating the curved assignment.
- Fixed scale to block norm (`RMS * sqrt(8)`), preserving Euclidean equivalence.
- Rerun `stage2_29a279e6...`: final collision `0.063999`, raw unique 9,287;
  occupancy L1/L2/L3 = 232/255/256; SID gate `allow=true`.

## Stage3 / Stage4 / R2
- Stage3: 150 epochs, 4 ranks, seed 42, beam 20; `2,355 / 24,772` hits,
  R@10 `0.095067`, below gate A `2,481`.
- Coupled trace: `decode_trace.npz`, `decode_trace_table.csv`,
  `decode_trace_manifest.json`, `rank_mismatches=0` as emitted by the run.
- Stage4: `audit_20261204T030828Z.json` -> `PASS`, `archive_ready=true`,
  `issues=[]`.
- R2: `r2:genrec/300/` (54 files).
- Gate B not started because A failed.
