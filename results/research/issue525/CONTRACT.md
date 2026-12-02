# Issue #525 contract — restore the CurvChart fixed-point scale

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvchart2_rq`, copied from the
graphcoord/graphm3 baseline plus the #524 mechanism with the audited defects repaired.
Paths, launcher, SID export, logging and hyperparameters remain framework-owned.

## Confirmed defects in #524
1. `apply_radial` used the raw norm as `psi`'s argument and never divided/multiplied by
   the fixed-point scale `r_*`, while `energy_ratio` used the dimensionless grid
   `q/r_*`. Forward, inverse and target therefore disagreed with the energy normaliser:
   real latent radii (~0.12) were expanded, heavy-tailed target radii (~3) were crushed,
   all four curvatures saturated at -0.47 and the audit loss was artificially halved.
2. The fixed-point radii used the fourth-moment estimator `sqrt(E[r^4]/E[r^2])` (target
   ~38 vs normal node norm ~2) and the reference grid included the `q=1.0` extreme point.
3. Calibration ran in `train()` mode; the exported SID collision was not asserted equal
   to the trainer collision; the summary still carried `issue: 488` labels.

## Fixes
- `apply_radial(v, c, radius)` uses `rho = ||v_k||/r_*`, output `r_* psi(rho)`, and a
  float64 single-rounding path; forward `f_c(h)/gamma`, inverse `f_{-c}(gamma u)`,
  target `f_c(Y)/gamma_Y`, all with the correct radii and gamma placement.
- Calibration radii are the robust `median(r)`; the 64-point grid uses midpoint
  quantiles `(i+0.5)/64`; calibration runs under `eval()` and restores the mode.
- The endpoint audit records measured energy ratios on real data
  (`actual_energy_ratio_h`, `actual_energy_ratio_y`); the exported SID collision must
  equal `final_collision` exactly; metadata uses `issue: 525` /
  `curvchart_energy_preserving`.

## Frozen inputs and protocol
Same frozen inputs as #524 (`train.parquet 813b24be...`, `undirected.npz 21307d05...`,
`item_ids d425d664...`, `metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...`).
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; SID gate < 0.40; Stage3 150 epochs / seed 42 / beam 20 / same-run trace;
Stage4 PASS; R2 archive. No repeat runs.
