# Issue #524 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvchart_rq` copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. Mechanism modules: `curvchart.py`,
`curvchart_reference.py`, model/trainer wiring.

- Frozen motif target reused: `results/research/issue488/motif_tri_coords.npz`
  sha256 `25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1`.
- Tests: `pytest tests -q` 55 passed; four-rank different-shard gloo smoke
  `DDP_OK ... chart_max_rank_diff=0.000000000000 head_max_rank_diff=0.000000000000`.
- Mechanical notes: alpha stays inside `DDP(model)`; `find_unused_parameters=True` is
  required because alpha is unused during the cold epochs; the end-of-500 calibration
  freezes latent and target reference grids on rank 0 and broadcasts the six buffers.

## Stage2 formal run (2026-12-03T06:05–06:08)
- dispatch/run `stage2_7d027182fbef471db836a2898a42a7dc`, four ranks, 1000 epochs, exit 0.
- SID sha256 `155bf14f5f06b84cb458d801e3a95bd27e0bbd1c85c0f39a54758cc2189bbfe8`;
  occupancy 239/256/256; collision 0.066720 (trainer) / 0.074179 (extended).
- chart endpoint: `c = [-0.4703, -0.4712, -0.4702, -0.4715]`,
  `gamma = [0.9830, 0.9563, 0.9689, 0.9807]`,
  `gamma_Y = [0.9784, 0.9583, 0.9528, 0.9293]`,
  radii before `[0.1261,0.1317,0.1257,0.1451]` -> after `[0.1231,0.1287,0.1225,0.1423]`.
- non-Euclidean readout `audit_loss 0.0206252`, swap delta `4.2100e-5`;
  `chart_max_rank_diff = 0.0`, `head_max_rank_diff = 0.0`.
- layered record `results/stage2_RQ-VAE/TIGER_2018_graphm3_curvchart_rq/stage2_metrics/155bf14f....json`
  written before any Stage3 score was read.

## Stage3 started
- variant `TIGER_2018_graphm3_curvchart_rq`; SID gate collision 0.074179,
  quant_error 0.05817, effective rank 4.635, `allow=true`; four ranks, pid 3648770.

## Stage3 same-run trace (2026-12-03T06:10:45)
- 24,772 rows: **2,265 hits, R@10 = 0.09143387695785564**.
- first failures L1/L2/L3/full = 11,492 / 9,136 / 1,109 / 770; survivors
  13,280 / 4,144 / 3,035; conditional L2|L1 0.31205, L3|L2 0.73238;
  `er = 0.103383 / 0.007268 = 14.224`.
- paired: graphm3 -203 (-0.820 pp), #523 -51 (-0.206 pp), #522 -32, #517 -115,
  base_rq +172 (+0.694 pp), R2 163 -285 (-1.150 pp), R2 123 -301 (-1.215 pp).
- curvature trajectory (epochs 501-1000, 500 rows): c -0.0026 -> -0.4703,
  gamma 0.9997 -> [0.9830,0.9563,0.9689,0.9807]; chart/head rank diffs 0.0.

## Stage4 and archive
- `stage4_audit`: `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/issue524/stage4_audit.json`).
- R2: `r2:genrec/224/` (51 files, 24 recall keys), log `r2_upload.log`.
