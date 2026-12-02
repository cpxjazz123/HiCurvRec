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
