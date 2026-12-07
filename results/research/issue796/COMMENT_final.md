## Part 1 complete — v13 widened balanced branch on graphm3, no training run

**INFRA_MODE = FROZEN.** Copied `graphcoord/TIGER_2018_graphm3_rq` file-by-file into
`stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v13_rq` (15 files identical, 2 modified: `graphcoord.py`
stable SVD, `train_rqvae.py` wiring; 0 missing), `model/*.py` byte-identical to the copy source.

**Mechanism (derived, not tuned).** Score and regime weight unchanged:
`z = 2.0·s_abs + 0.5·s_global + 0.2·s_local`, `alpha = clip(A/A_ref,0,1)`. Only the balanced map changes:
`f_bal = cap·u/(cap+|u|)`, `u = z / ((q75−q25)/1.349)`, `cap = g_wedge/g = 2.51733`
(`g = 0.16092`, frozen `g_wedge = 0.405094`), so the saturated log-amplitude equals the wedge gain.
`alpha = 1` keeps the frozen v11 asymmetric map on the raw score.

**Diagnosis (frozen `issue572` calibration, 146,894 graphm3 edges):**

| arm | min | q25 | q50 | q75 | max | mean | std |
|---|---|---|---|---|---|---|---|
| v11 | 0.4837 | 0.8395 | 0.9117 | 0.9632 | 1.0717 | 0.8914 | 0.0986 |
| v12 | 0.8552 | 0.9078 | 0.9854 | 1.0758 | 1.1239 | 0.9908 | 0.0834 |
| **v13** | **0.6975** | **0.9012** | **0.9909** | **1.0670** | **1.1653** | **0.9812** | **0.0980** |

Rank-32 spectrum: effective rank 31.2538 (v12) → 31.3426 (v13); the informative tail above the 1.25 block
rises (σ10 1.0653 → 1.0791). Procrustes: v13 m3 onto v12 m3 **0.14075** (> 0.05 → substantive new target,
digest `48e43734…` vs v12 `a0955d49…`); v13 graphwedge onto v11 graphwedge **2.24e-10 < 0.05**, kernel
field max abs difference **2.15e-13**.

**Target:** `results/research/issue796/graphm3_geokernel_v13_coords.npz`,
sha256 `d9ae32121a5c3a216bda28270c1bbbc49ea0c654538dfc9850db1929f480b861`,
digest `48e437346e0ae745dd79880a0db2ab551988720cf421042ddc5b1ce1cb9acdfe`, 7,852 valid;
sidecar `target_identity.json` carries `path`/`sha256`/`content_digest`.

**Verification:** `59 passed in 104.37s` (zero-curvature bit equality, `c→0` continuity, positive/mixed
compatibility, self-loop removal, same-degree control, unsorted-CSR alignment, gradcheck, zero weight,
widened-range, cross-motif fidelity, model zero-diff); real `world_size=4` DDP smoke
`DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

**Not run, by the issue's boundary:** Stage2 training, SID export/admission, Stage3, Stage4, R2.
`H4` (recall effect) stays open for the authorised run issue. Evidence: `results/research/issue796/`
(`DIAGNOSIS.md/.json`, `PROVENANCE.json`, `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`,
`PYTEST_RED.log`, `DDP_SMOKE.log`, `VERDICT.md`, `RUN_LOG.md`).
