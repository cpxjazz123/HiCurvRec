# Issue #593 contract — CompScaledRicciRQ v2

Mode `FROZEN`. Two new trees copied from the `#591` candidate lineage and repaired; the frozen
baseline, `#591` history, `tools/`, `assets/` and `model/layers.py` are untouched.

## Repaired defects
1. spherical cohesion: `sph = _kernel_pair(d_pos, beta_plus, sigmas, lower_one=True)`, so
   `K_sph = 1 + beta_plus * exp_pair`; the duplicate `0.5` is gone.
2. `beta_comp` participates in the early return and the positive-scale branch.
3. `kernel_weight_min/max/mean` use the real `hyp * comp * sph`, verified against
   `kernel_adj.data / a.data`; `num_components_valid` excludes degree-zero nodes and records
   `unscaled_top10`, `unscaled_top32_small_comp_dims`.
4. The m3 analysis binds m3 references only; its first-failure full bucket is the remainder
   `n - hit - L1 - L2 - L3` (783 / 856 for `#591`).

## Causal path and predictions
`W` → component-scaled zero-diagonal diffusion → rank-32 SVD → coordinates; the signed kernel is
`hyp * comp * sph`. Restoring the designed `sph` must recover `kernel_sph_max 1.2671` (wedge) and
`1.0941` (m3). Prediction A: hit count returns near `#579` (2,610) and clears 2,481. Prediction B:
if the repaired mechanistics are the cause of the `#591` drop, B clears 2,468; otherwise it fails
and the negative result stands as evidence that the target repair is not sufficient.

## Gates
A `graphwedge` ≥ 2,481; B `graphm3` ≥ 2,468, run only after A passes. Single run, no seeds,
no ablation, no reference retraining.
