## Part 1 complete — v14 non-saturating regime weight and four-motif kernel, no training run

**INFRA_MODE = FROZEN.** Copied `graphcoord/TIGER_2018_graphrecip_rq` file-by-file into
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v14_rq` (14 identical, 2 modified: `graphcoord.py`
stable SVD, `train_rqvae.py` wiring; 0 missing); `model/*.py` byte-identical.

**Mechanism (derived, no new fitted constant).** `rho = negative_mass / A_ref`;
`alpha = rho·exp(1−rho)` — exactly 0 at all-positive curvature, exactly 1 at the wedge calibration
(`rho=1`), and `0.07502` at the reciprocal calibration (`rho=5.248`), so the wedge-calibrated envelope
is no longer transferred to a curvature regime it was never calibrated on. The balanced branch now uses
the median-centred score `u = (z−q50(z))/((q75−q25)/1.349)` with `cap = g_wedge/g`; the asymmetric
branch keeps the raw score and the frozen v11 envelope. The score (`2.0 s_abs + 0.5 s_global + 0.2
s_local`, `D_full`) and `g_eff` are unchanged; no motif branch, no lookup, no `K_-·K_+`, no `+1` head.

**Four motifs, one formula (diagnosis):**

| motif | rho | alpha | enhanced | mean | Procrustes vs reference |
|---|---|---|---|---|---|
| graphwedge | 1.000 | 1.000 | 5.65% | 0.6712 | **2.24e-10 vs v11** (field identical) |
| graphm3 | 0.000 | 0.000 | 50.0% | 0.9871 | **0.00814 vs v13** |
| graphm4 | 0.000 | 0.000 | 50.0% | 1.0149 | 0.04252 vs v11 |
| **graphrecip** | 5.248 | **0.07502** | **49.02%** | **0.9652** | 0.05238 vs v13 (materially new) |

graphrecip kernel `[0.6391, 0.8033, 0.9875, 1.1278, 1.3081]`, median `0.9875`, `median |log K|`
`0.2522 → 0.1497`; effective rank `31.9402`. The `98.07%`-damped collapse of v13 is gone.

**Target:** `results/research/issue802/graphrecip_geokernel_v14_coords.npz`,
sha256 `6103266258744e2c48e6dbe353f3844a89a2555a1154afe9bbe52e9bcb2a1eeb`,
digest `3a2289a13107d66a155893713ef42b645e6d2bfeffd5c1752db6953a5f0bf9fb`, 2,052 valid;
sidecar carries `path`/`sha256`/`content_digest`, `asymmetry`, `asymmetry_rule`, `balanced_centering`,
`z_median`, `robust_scale`.

**Verification:** `57 passed in 8.03s` (zero-curvature `≡1` + bit-identical `GR.build_arrays`, `c→0`
both signs, `g→0+` bound, positive/mixed compatibility, self-loop removal, reciprocal-only motif,
unsorted-CSR stored-order weights, stable SVD perturbation, gradcheck, zero weight, four-motif
consistency); real `world_size=4` DDP smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

**Not run:** Stage2, SID export/admission, Stage3, Stage4, R2. Evidence: `results/research/issue802/`
(`DIAGNOSIS.md/.json`, `PROVENANCE.json`, `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`,
`PYTEST_RED.log`, `DDP_SMOKE.log`, `CONTRACT.md`, `VERDICT.md`, `RUN_LOG.md`).
