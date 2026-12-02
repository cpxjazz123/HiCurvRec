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
