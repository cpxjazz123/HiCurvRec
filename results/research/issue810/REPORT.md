# Issue #810 report: K_geo v17 on graphrecip (Part 1)

Locked baseline HEAD `b98f454123`; candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq`. FROZEN mode;
no Stage2, SID export/admission, Stage3 or Stage4 was run. `PROVENANCE.json` records
`source_matches_baseline = true` for the copy source at that commit.

## Changes

- `graphcoord.py`: ported the v15/v16 stable truncated SVD (`DEGENERATE_RTOL = 0.01`, margin `rank+8`, canonical
  rotation of near-degenerate groups by the fixed graph projection `p_i = 1 + 0.5 sin(2πi/n)`), bit-identical to v16.
- `train_rqvae.py`: wired to `geokernel_v17_recip`, `ARM_NAME = TIGER_2018_graphrecip_geokernel_v17_rq`, target and
  identity hash-bound (`v17 target sha256 file == identity.target_sha256`), issue-810 metadata.
- `geokernel_v17_recip.py` (new): v16 kernel with `alpha = rho·exp(-(rho-1)^2)` and `norm_weight = 0.5(1-gate)`.
- `zero_diag.py`, `curvdiff_mixed.py`, `tests/test_stable_svd.py`: carried over from v16 unchanged.
- `tests/test_geokernel_v17_recip.py`: v17 specs (Gaussian alpha, gated norm, pure-contrast reciprocal limit,
  reference fidelity, diagnosis binding).

## Results

- Target `results/research/issue810/graphrecip_geokernel_v17_coords.npz`:
  sha256 `87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8`, digest
  `c5def6a105a49fa02c91753ab09c5a2d0274299b16e905cdc8405625e25ccd62`, 2,052 valid.
- `alpha = 7.65e-8`, `norm_weight_effective = 7.29e-9`, `abs_weight_effective = 2.92e-8`,
  `local_weight_effective ≈ 1`; kernel `[0.6264, 1.5972]`, mean `1.1069`, enhanced `49.44%`.
- Field vs v9: Pearson `0.9744`, Spearman `0.9647`; vs v16 Pearson `0.9737`, Spearman `0.9647`; vs #729
  Pearson `0.8890`, Spearman `0.8820`. Target Procrustes vs v16/v15/v9/#729:
  `0.8195 / 0.4858 / 0.8193 / 0.3397`.
- Constant-0.5 control: Pearson vs v9 `1.0000`, Procrustes vs v9 `2.15e-8`, vs v16 `0.00748` -> rejected (it only
  re-creates the v9 mechanism).
- Reference fidelity (field Pearson/Spearman and target Procrustes vs v11/v13): graphwedge `1.0000/1.0000`,
  `0.0435`; graphm3 `0.9999/1.0000`, `0.0081`; graphm4 `0.9931/0.9987`, `0.0425`; all Procrustes `< 0.05`.
- Tests: 59 passed (7.08 s). DDP: `world_size=4` gloo, finite non-zero gradient. Red proof: v16 fails the two v17
  specs (alpha 0.0750, norm 0.5).

## Files

`DIAGNOSIS.md`/`DIAGNOSIS.json`, `TARGET_COMPARE.json`, `PROVENANCE.json`, `MODULE_CHECKS.json`, `HYPOTHESES.json`,
`PYTEST.log`, `DDP_SMOKE.log`, `RED_PROOF.log`, `BUILD_TARGET.log`, `DIAGNOSIS.log`, `PROVENANCE.log`.

## Limits

The Stage3 recall gate belongs to the next (authorised) run issue; this issue's evidence is the target construction,
kernel distribution, unit/DDP checks and the white-box comparison only.
