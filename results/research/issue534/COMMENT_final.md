## Issue #534 closed — GyroCleanRQ: clean decoder + full-code Gyro-Linear readout

Frozen protocol, one formal run, 24,772 test rows.

**Stage2** `stage2_84d5a5f6ceb24e1398a0fbad7109d3d7`: collision 0.072062, audit_loss
0.043460 (better than #517's 0.04421), frozen per-part tau 0.0775/0.0805/0.0870/0.0852,
curvatures -0.363/-0.411/-0.405/-0.409, zero rank drift. Euclidean encoder/RQLayer
(incl. L3 Sinkhorn)/decoder byte-identical to the graphm3 baseline.

**Stage3** `Dec-03-2026_10-31-14`: R@10 **0.09086872275149362** (2,251 hits), R@5
0.07338931. Paired on the same rows: graphm3 -217, gyrocurv2 -129, r2_163 -299,
r2_123 -315.

**Decomposition**: L1/L2/L3 first failures 11,837/8,652/1,256, 4th-code 776; conditional
L2|L1 0.3311, L3|L2 0.7067. The clean decoder removes #517's collision cost (4th-code
857 → 776) but every prefix level degrades relative to graphm3.

**Conclusion**: the pure readout geometry does not transfer. A better fit of the motif
coordinates under the signed geodesic is not a ranking channel; #517's gains depended on
its four-supervision-sum construction, not on the readout alone. H1/H2/H5 refuted, H3/H4
supported. This closes the pure-readout line of the curvature family.

**Stage4** PASS, `archive_ready=true`, `issues=[]`
(`audit_20261202T234413Z.json`). **R2** `r2:genrec/233/` (50 files, ledger 248).
Evidence: `results/research/issue534/{DIAGNOSIS,CONTRACT,VERDICT}.md`,
`stage3_analysis.json`, `stage2_metrics/20cec4b9....json`.
