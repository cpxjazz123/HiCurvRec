# Issue #525 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvchart2_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` plus the repaired CurvChart.

- Fixed-point scale: `median(r)` per part; grid `(i+0.5)/64`.
- `apply_radial(v, c, r_*)`: `rho=||v||/r_*`, output `r_* psi(rho)`; float64 single
  rounding; inverse `f_{-c}(gamma u)` with gamma inside the radial argument.
- `calibrate_chart` runs in `eval()` and restores the mode; measured energy ratios and the
  exported collision equality are recorded.
- Tests: `pytest tests -q`; four-rank different-shard smoke with
  `chart_max_rank_diff == 0.0` and `head_max_rank_diff == 0.0`.
