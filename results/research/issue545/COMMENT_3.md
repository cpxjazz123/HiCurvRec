## Issue #545 — Stage3 negative; Stage4/R2 blocked by the target-identity contract

**Stage3** (`Dec-03-2026_16-02-25`, four ranks, 150 epochs, beam 20, same-run trace):
`test_R@10 = 0.09119166801227192` (**2,259 hits**), `test_R@5 = 0.074035201`.
`test_final.json` sha `53383edc…`; `decode_trace.npz` sha `f8a3544e…` (`rank_mismatches=0`).

Paired on the same 24,772 rows: +166 vs base_rq; **−209 vs graphm3** (2,468); −53 vs #542;
−121 vs gyrocurv2; −192 vs graphwedge; −47 vs graphm4; −45 vs graphffl; −291 vs R2 163;
−307 vs R2 123.

First failures L1/L2/L3/4th = **12,979 / 7,888 / 862 / 784**; `L2|L1 0.33113`,
`L3|L2 0.77926`, `full|L3 0.25764`; `er = 12.29044`. The L1 loss (+708 vs graphm3) dominates;
L2/L3 improve but do not compensate.

**Geometry diagnostic (offline, 26,212 held-out pairs):** SVD32 log distortion `0.177669`,
c=0 stress refinement `0.004711`, adaptive `c*` `0.006206` raw. The c=0 control beats the
adaptive target on every mean/median metric in both frames; the issue's literal gate vs SVD32
passes with `max|c*| = 0.3413`. The gain is from stress refinement, not curvature; column
standardization amplifies this (adaptive raw `0.0062` → standardized `0.0613`).

**Stage4:** `audit_20261203T051134Z.json` → `FAIL`, `archive_ready=false`, one issue:
`stage2_target_identity` expects the #488 identity read from `stage2_RQ-VAE/<arm>/graphcoord.py`
but the persisted #545 target is `results/research/issue545/motif_tri_curvdiff_coords.npz`
(sha `d9d4183b…`, digest `cc57aabf…`, rule `genrec.issue545.motif_tri_curvdiff/1`).
`upload_stage3.py::check_stage2_target` uses the same resolver and refuses R2.

This is a public-Infra gap, not a mechanism failure: the target-identity contract hardcodes
`graphcoord.py`, which #545 requires to stay byte-identical to #488. Evidence and options are in
`results/research/issue545/INFRA_FAULTS.md` (A: per-candidate identity record/second module;
B: owner waiver; C: authorized BUILD change). Issue remains **OPEN / INFRA_BLOCKED** at the
packaging step. `VERDICT.md`, `stage3_analysis.json`, `PROVENANCE.json` and the full run log are
under `results/research/issue545/`.
