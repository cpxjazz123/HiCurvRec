## Part 1 complete — v13 unified kernel migrated to graphrecip, no training run

**INFRA_MODE = FROZEN.** Copied `graphcoord/TIGER_2018_graphrecip_rq` file-by-file into
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v13_rq` (14 identical, 2 modified: `graphcoord.py`
stable SVD, `train_rqvae.py` wiring; 0 missing); `model/*.py` byte-identical.

**Mechanism.** The #796/#797 formula verbatim, bound to the frozen `issue729` reciprocal calibration
(sha256 `901f4a83…`, digest `5e4c4541…`) and `GR.reciprocal_adjacency`: `z = 2.0 s_abs + 0.5 s_global
+ 0.2 s_local` with `D_full`; `alpha = clip(negmass/A_ref,0,1)`; `f_bal = cap·u/(cap+|u|)`,
`u = z/((q75−q25)/1.349)`, `cap = WEDGE_GAIN_REF/g = 0.86507`; `m_asym` = v11 affine envelope;
`m = (1−alpha) f_bal + alpha m_asym`; `K = exp(g_eff m)` with `g_eff = g·clip(‖c‖/‖c_ref‖,0,1)`.
No refit, no motif branch, no lookup, no `K_-·K_+`, no `+1` head.

**Diagnosis (7,156 reciprocal edges, 2,052 valid items):**

| arm | min | q25 | q50 | q75 | max | mean | std | enhanced |
|---|---|---|---|---|---|---|---|---|
| v9 (tanh) | 0.6261 | 0.7991 | 0.9771 | 1.3837 | 1.5967 | 1.0706 | 0.3192 | 47.79% |
| **v13** | **0.1401** | **0.6166** | **0.7771** | **0.8669** | **1.2291** | **0.7194** | **0.2099** | **1.93%** |

`alpha = 1.0` (negative mass `0.7444`; the calibration is beyond `A_ref`), so the migrated kernel runs
the frozen asymmetric branch; `balanced_cap 0.86507`, `robust_scale 1.99765` (recorded, inactive here).
Field max abs difference vs v9 `1.4509`; Procrustes onto the v9 target `0.8213` on 2,052 shared items —
a new target. Target `0cdccbb0…` (digest `1147c0ff…`), sidecar carries `path`/`sha256`/`content_digest`.

**Risk recorded (not changed):** the v11 envelope is damping-dominated on this heavy-negative-tail
score (`z` q50 `-0.9645`, min `-14.52`): 98.07% of edges damped. The formula is the issue's prescribed
migration; the Stage2/3 run decides whether that damping helps or removes signal.

**Verification:** `56 passed in 7.40s` (zero-curvature bit equality with `GR.build_arrays`, `c→0` both
signs, `g→0+` bound, positive/mixed compatibility, self-loop removal, reciprocal-only motif, unsorted
CSR stored-order weighting, stable SVD perturbation, gradcheck, zero weight, model zero-diff); real
`world_size=4` DDP smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

**Not run:** Stage2, SID export/admission, Stage3, Stage4, R2. Evidence: `results/research/issue799/`
(`DIAGNOSIS.md/.json`, `PROVENANCE.json`, `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`,
`PYTEST_RED.log`, `DDP_SMOKE.log`, `CONTRACT.md`, `VERDICT.md`, `RUN_LOG.md`).
