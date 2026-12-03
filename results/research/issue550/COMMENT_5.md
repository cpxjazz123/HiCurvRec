## Issue #550 closed — the three #545 defects are fixed; the wedge arm clears its bar

**Stage3** (`Dec-03-2026_16-49-25`, four ranks, 150 epochs, beam 20, same-run trace):
`test_R@10 = 0.09902309058614565` (**2,453 hits**), `test_R@5 = 0.0807363`.
Paired: **+2 vs graphwedge** (2,451), −15 vs graphm3 (2,468), +194 vs #545, +141 vs #542,
−97 vs R2 163, −113 vs R2 123, +360 vs base_rq.

First failures L1/L2/L3/4th = `13,179 / 7,854 / 507 / 779`; `L2|L1 0.32252`,
`L3|L2 = 0.86440` (graphwedge `0.77825`), `full|L3 0.24103`; `er = 14.01552`.
L3 improves strongly; L1 (+372) and 4th (+117) offset it, net +2.

**Fixes:** full-autograd `sqrt(|c|)` (no `float(c.detach())`; gradcheck all branches), complete
`exp→Möbius→log` for general two-point pairs, dynamic block RMS scales, and a global isotropic
endpoint sd. Held-out raw: adaptive `0.004835` < c=0 `0.008128` < SVD32 `0.047605`; isotropic:
c=0 `0.008280` < adaptive `0.042330` < SVD32 `0.048697` (caveat recorded).
`c*=[-0.3187,+0.6222,+0.6609,+0.6451]`; target sha `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`;
coverage `0.9990929248135456`.

**Verification:** 52 tests (gradcheck, continuity, isotropy, synthetic tree `0.007123<0.018790`
with negative curvature and sphere `0.000218<0.004359` with positive curvature), 6 mutations,
four-rank smoke, SID gate 0.0339, Stage4 PASS `audit_20261203T055902Z.json`, R2 `r2:genrec/242/`
(51 files, ledger 257).

**C11:** 2,453 > 2,451, so phase one is achieved; the identical-mechanism migration to
graphm3/m4/ffl is the next three-arm phase and is recorded as the phase-two program.
Evidence: `results/research/issue550/{VERDICT.md,RUN_LOG.md,DIAGNOSIS.md,CONTRACT.md,HYPOTHESES.json,curvdiff_stats.json,stage3_analysis.json}`.
