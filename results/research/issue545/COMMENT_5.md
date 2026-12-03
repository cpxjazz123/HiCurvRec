## Issue #545 closed — CurvDiffEmbedRQ negative; packaging resolved

**Stage3** (`Dec-03-2026_16-02-25`, four ranks, 150 epochs, beam 20, same-run trace):
`test_R@10 = 0.09119166801227192` (**2,259 hits**), `test_R@5 = 0.0740352`.
Paired: **−209 vs graphm3** (2,468), −53 vs #542, −121 vs gyrocurv2, −192 vs graphwedge,
−47 vs graphm4, −45 vs graphffl, −291 vs R2 163, −307 vs R2 123, +166 vs base_rq.
First failures L1/L2/L3/4th = `12,979 / 7,888 / 862 / 784`; `L2|L1 0.33113`,
`L3|L2 0.77926`, `full|L3 0.25764`; `er 12.29044`. The +708 L1 loss dominates; L2/L3 improve.

**Geometry:** SVD32 held-out raw log distortion `0.177669`; c=0 stress refinement `0.004711`;
adaptive `c*` `0.006206` (`c* = [+0.3243, +0.3413, +0.3251, +0.3207]`). The issue's literal gate
vs SVD32 passes, but the c=0 control beats the adaptive target on every mean/median metric in both
frames, and column standardization erases most of the curvature geometry (`0.0062 → 0.0613`).
The gain over SVD32 is stress refinement, not curvature. H2 and H4 refuted; H3/H5/H6 supported.

**Packaging:** the Stage4/R2 target-identity contract could not represent a target built by a new
module. The owner-directed minimal BUILD extension adds an optional
`stage2_RQ-VAE/<arm>/target_identity.json` sidecar (legacy `graphcoord.py` fallback unchanged) and
regression tests (`tools/stage4/tests/test_target_identity.py`, 14 pass). Stage4
`audit_20261203T051726Z.json`: PASS, `archive_ready=true`, `issues=[]`. R2 `r2:genrec/241/`
(51 files, ledger 256). No existing target, metric or source was rewritten.

**Evidence:** `results/research/issue545/{VERDICT.md,RUN_LOG.md,DIAGNOSIS.md,CONTRACT.md,HYPOTHESES.json,INFRA_FAULTS.md,stage3_analysis.json,curvdiff_stats.json}`;
run `stage2_289b7bbad1dd46cdb70844d82d65f6bc`; SID sha `54d30648…`; trace sha `f8a3544e…`.
All acceptance items C1–C10 PASS, C11 not applicable (2,259 ≤ 2,468). Closing COMPLETED with a
negative scientific result.
