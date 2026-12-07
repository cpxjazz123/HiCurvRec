## Part 1 complete — v15 signed curvature block weights with a rho gate, no training run

**INFRA_MODE = FROZEN.** Copied `graphcoord/TIGER_2018_graphrecip_rq` file-by-file into
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq` (14 identical, 2 modified: `graphcoord.py`
stable SVD, `train_rqvae.py` wiring; 0 missing); `model/*.py` byte-identical.

**Mechanism (v14 framework preserved).** `z = 2.0 s_abs + 0.5 s_global + lw(rho)·s_local` with
**signed** block weights `w_k = c_k/Σ|c|` and the parameter-free gate
`lw(rho) = 0.2 + 0.8·(1 − exp(−max(rho−1,0)²))`, which is exactly 0 at the three reference
calibrations (graphm3/graphm4 rho=0, graphwedge rho=1) and saturates at graphrecip (rho=5.2478,
lw≈1). `alpha = rho·exp(1−rho)`, the median-centred balanced map, `cap = g_wedge/g` and the frozen v11
asymmetric envelope are unchanged. No new fitted constant; no motif branch, no lookup,
no `K_-·K_+`, no `+1` head.

**Four motifs, one formula:**

| motif | rho | lw | enhanced | Procrustes vs reference |
|---|---|---|---|---|
| graphwedge | 1.000 | 0.200 | 5.0% | **0.04347 vs v11** |
| graphm3 | 0.000 | 0.200 | 50.0% | **0.00814 vs v13** |
| graphm4 | 0.000 | 0.200 | 50.0% | **0.04252 vs v11** |
| graphrecip | 5.248 | **1.000** | **49.39%** | 0.48379 vs v14; 0.72863 vs v9 |

All fidelity bars hold (`< 0.05`). On graphrecip the signed local term removes the inverted ordering:
edge-field Pearson vs v9 `−0.6884 → −0.0684`, Spearman `−0.6024 → +0.0071` (the v14 field was
strongly anti-correlated with v9; v15 is order-orthogonal with a slight positive rank correlation);
kernel `[0.6186, 1.3412]`, median `0.9891`, mean `0.9818`; weighted-adjacency diffusion effective rank
`31.9472`. The v9 target is not reproduced (v9 lacks `2·s_abs`), so this is alignment of the local
mixed-curvature ordering, not replication.

**Target:** `results/research/issue805/graphrecip_geokernel_v15_coords.npz`,
sha256 `cb0b19637ae8c11a7cdb0f579b2547aab51a188e6c0f5bac37301110d153e750`,
digest `bf098055c22fe5c4ae01afdaa6f0f1e3ad96b22823c4f43d5c6b2e843b632aa5`, 2,052 valid;
sidecar carries `path`/`sha256`/`content_digest`, `local_block_weight_mode: signed`,
`local_weight_effective`, `signed_gate`, `signed_gate_rule`.

**Verification:** `59 passed in 79.26s` (zero-curvature `≡1` + bit-identical `GR.build_arrays`, `c→0`
both signs, `g→0+` bound, positive/mixed compatibility, self-loop removal, reciprocal-only motif,
unsorted-CSR stored-order weights, stable SVD perturbation, gradcheck, zero weight, four-motif
consistency); real `world_size=4` DDP smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

**Not run:** Stage2, SID export/admission, Stage3, Stage4, R2. Evidence: `results/research/issue805/`
(`DIAGNOSIS.md/.json`, `PROVENANCE.json`, `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `PYTEST.log`,
`PYTEST_RED.log`, `DDP_SMOKE.log`, `CONTRACT.md`, `VERDICT.md`, `RUN_LOG.md`).
