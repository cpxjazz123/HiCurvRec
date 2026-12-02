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

## Stage2 formal run (2026-12-03T06:34–06:37)
- dispatch/run `stage2_fcc703953934444ba23c730e5b13fff2`, four ranks, 1000 epochs, exit 0.
- SID sha256 `67cb4a474e23051875795ef25ec3348c0c0d5ddd3b1b0972f6c811230c0792a1`;
  occupancy 230/237/256; collision 0.086878 (trainer) == 0.086878 (exported raw tokens);
  extended SID collision 0.101290.
- fixed-point radii (median, head meta): h `[0.06967,0.06902,0.07442,0.07176]`,
  y `[0.41373,0.22866,0.15817,0.14169]` (heavy-tail median far below the ~2.8 node norm).
- endpoint `c = [0.4684,0.4437,0.4531,0.4637]` (positive branch),
  `gamma_h=[1.1347,1.1361,1.1349,1.1110]`, `gamma_y≈2.8-3.2`;
  measured `actual_energy_ratio_h=2.4221`, `actual_energy_ratio_y=1.0869`;
  audit_loss 0.043760, swap 5.666e-5; chart/head rank diffs 0.0.
- layered record `results/stage2_RQ-VAE/TIGER_2018_graphm3_curvchart2_rq/stage2_metrics/67cb4a47....json`.

## Stage3 started
- variant `TIGER_2018_graphm3_curvchart2_rq`; SID gate collision 0.10129,
  quant_error 0.05703, effective rank 6.007, `allow=true`; four ranks, pid 4092252.

## Stage3 same-run trace (2026-12-03T06:40:43)
- 24,772 rows: **2,281 hits, R@10 = 0.09207976747941224**.
- first failures L1/L2/L3/full = 12,217 / 7,827 / 1,320 / 1,127; survivors
  12,555 / 4,728 / 3,408; conditional L2|L1 0.37658, L3|L2 0.72081;
  `er = 0.091878 / 0.008229 = 11.166`.
- paired: graphm3 -187 (-0.755 pp), #524 +16 (+0.065 pp), #523 -35, #517 -99,
  base_rq +188 (+0.759 pp), R2 163 -269, R2 123 -285.
- curvature (500 per-epoch rows): c 0.0025 -> 0.4703 mean, gamma 1.0 -> 1.13.

## Stage4 and archive
- `stage4_audit`: `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/issue525/stage4_audit.json`).
- R2: `r2:genrec/226/` (52 files, 24 recall keys), log `r2_upload.log`.
