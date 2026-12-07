## Part 1 complete — v16 gated `s_abs`, tanh balance and the v9 limit, no training run

**INFRA_MODE = FROZEN.** Copied `graphcoord/TIGER_2018_graphrecip_rq` file-by-file into
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq` (14 identical, 2 modified: `graphcoord.py`
stable SVD, `train_rqvae.py` wiring; 0 missing); `model/*.py` byte-identical.

**Mechanism (no new fitted constant).** Same parameter-free gate `gate = 1 − exp(−max(rho−1,0)²)`
(`rho = negative_mass/A_ref`): `abs_weight = 2.0(1−gate)`, `lw = 0.2+0.8·gate`,
`amp = (1−gate)·f_bal(z−q50) + gate·tanh(z)`; `alpha = rho·exp(1−rho)`, the frozen v11 envelope and
`g_eff` are unchanged. At `rho ≤ 1` the gate is exactly 0, so the formula reduces to v15 (hence v11 /
v13); at graphrecip `z` becomes the v9 score `0.5 s_global + s_local` and the amplitude becomes
`tanh(z)`.

**Four motifs, one formula:**

| motif | rho | gate | abs_w | lw | enhanced | Procrustes |
|---|---|---|---|---|---|---|
| graphwedge | 1.000 | 0 | 2.0 | 0.2 | 5.0% | **0.04347 vs v11** |
| graphm3 | 0.000 | 0 | 2.0 | 0.2 | 50.0% | **0.00814 vs v13** |
| graphm4 | 0.000 | 0 | 2.0 | 0.2 | 50.0% | **0.04252 vs v11** |
| **graphrecip** | 5.248 | 1 | **0.0** | **1.0** | **46.42%** | 0.72883 vs v15; **0.00748 vs v9** |

On graphrecip the field reaches the v9 kernel: **Pearson 0.9999 / Spearman 1.0000**, max per-edge
`|ΔK| 0.0412`; the built target's Procrustes vs v9 is **0.00748 < 0.15**, while vs v15 it is 0.72883
(a materially new target). Kernel `[0.5940, 1.5692]`, median `0.9688`, mean `1.0570`; weighted
diffusion effective rank `31.9531`. The residual gap to v9 is only the 7.5% asymmetric blend
(`alpha = 0.075`); no knob was added to remove it.

**Target:** `results/research/issue808/graphrecip_geokernel_v16_coords.npz`,
sha256 `b70ebfa12cdc73354175980a9040c98f4bc36e5ac1a5256b0a09eb8b9bc12577`,
digest `9b7ceede9b9571a34027b25bfdf52db2695b65276610d40f963856a69ac9a091`, 2,052 valid;
sidecar carries `path`/`sha256`/`content_digest`, `abs_weight_effective` (~2.9e-8),
`local_weight_effective` (1.0), `amplitude_gate_rule`.

**Verification:** `58 passed in 7.29s` (zero-curvature `≡1` + bit-identical `GR.build_arrays`, `c→0`
both signs, `g→0+` bound, positive/mixed compatibility, self-loop removal, reciprocal-only motif,
unsorted-CSR stored-order weights, stable SVD perturbation, gradcheck, zero weight, gate/amplitude
closed forms, four-motif consistency); real `world_size=4` DDP smoke
`DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

**Not run:** Stage2, SID export/admission, Stage3, Stage4, R2. Evidence: `results/research/issue808/`
(`DIAGNOSIS.md/.json`, `PROVENANCE.json`, `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`,
`PYTEST_RED.log`, `DDP_SMOKE.log`, `CONTRACT.md`, `VERDICT.md`, `RUN_LOG.md`).
