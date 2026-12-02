# Issue #527 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_isocurv_rq`.

- Prefix-curved L1/L2, exact pullback, Euclidean L3 + native Sinkhorn, native decoder.
- Latent recalibration at epochs 525..975 step 25 in eval mode, rank 0 + broadcast;
  target scale frozen at epoch 500.
- `gamma` uses a 1024-point midpoint quadrature on the frozen radius distribution
  (the 64-point record grid biases the heavy tail by ~2.1% at c=0.4).

## Engineering fault in run stage2_246ecf7314034382a3cbba08bb24789a
Training stopped at epoch 521-522 with `ValueError: Cannot center a constant distance matrix`
in the L3 Sinkhorn path. Root cause: `psi` evaluated `sinh(a*rho)` on the unbounded domain
even when the rho>3 linear branch was selected; extreme radii overflowed to inf and the
zero-weighted backward produced NaN, poisoning the codebooks. Fix: clamp the sinh argument
to `RHO_CAP` (the cap branch is linear) and add an extreme-radius gradient regression test.
The dispatch is superseded and is not a formal run.

## Stage2 formal run (2026-12-03T07:14–07:16)
- dispatch/run `stage2_86339d82513b43d7b2d480928e88cbea`, four ranks, 1000 epochs,
  exit 0, wall 127.4 s; source digest `65b10842ed49...`; smoke PASS (254/248/246,
  collision 0.084056).
- SID sha256 `b4a5aaaab57cf563411b70b096b5fcb87d8a158ac6e520632bb6f74f0f8403c3`;
  occupancy 237/255/256; trainer collision 0.084862 == exported raw tokens;
  layered `l3_collision` 0.095545 (same `sid_sha256` keyed record).
- calibration: radius_h at epoch 500 `[0.0684,0.0703,0.0709,0.0745]`, drifts down to
  `~0.062` by 575 then up to `[0.1070,0.1184,0.1034,0.1159]` at 975; recalibrations
  broadcast every 25 epochs, static 976–1000.
- endpoint `c = [0.4677,0.4502,0.4547,0.4607]`, `gamma_h ≈ 1.76–1.84`;
  **`actual_energy_ratio_h = 1.01045`** and `actual_energy_ratio_y = 1.00085`
  (vs #525 2.4221 / 1.0869) — the drift explosion is gone.
- audit_loss 0.042286 (vs #525 0.043760), swap 5.230e-5; chart/head rank diffs 0.0.
- layered record `results/stage2_RQ-VAE/TIGER_2018_graphm3_isocurv_rq/stage2_metrics/b4a5aaaa....json`.

## Stage3 started
- variant `TIGER_2018_graphm3_isocurv_rq`; SID gate collision 0.09555, quant_error 0.1021,
  effective rank 5.935, `allow=true` (quant_error warning only); four ranks, pid 478525.
