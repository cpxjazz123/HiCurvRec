# Issue #523 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv2_rq` copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.

- Base commit at copy: see `PROVENANCE.json`.
- Frozen Ricci target reused: `results/research/issue522/motif_tri_ricci.npz`,
  sha256 `d82b20e0b34f1068b3944c37194d9a87f9d108664620dfc8cf1549a52673750e`.
- Fixes: mandatory `cold_curvature`, three explicit `False` call sites, joint
  head+field all-reduce/clip helper, field state embedded in the head checkpoint,
  per-epoch curvature snapshots, endpoint `field_max_rank_diff`.
- Tests: `pytest tests -q` 71 passed; four-rank different-shard gloo smoke
  `DDP_OK ... field_max_rank_diff=0.000000000000`.

## Stage2 formal run (2026-12-03T05:18–05:20)
- dispatch/run `stage2_b59c9f56be034ed8b038e9a20c6ebc68`, four ranks, 1000 epochs, exit 0.
- SID sha256 `699a24aae150e282a7174fff8fe1d3a5678e8bf35eb28aa381feb7c92bb483bd`;
  occupancy 236/255/256; collision 0.073171 (trainer) / 0.073473 (extended).
- non-Euclidean audit: `audit_loss 0.0451188`, swap delta `6.3673e-5`;
  endpoint `field_max_rank_diff = 0.0` (field state embedded in `graphcoord_head.pth`).
- curvatures: prefix mean 0.02492, std 0.07044, 66.59% positive;
  `c3 = [0.00288, 0.01050, 0.03475, 0.01400]`; Ricci Pearson 0.3500 / Spearman 0.3205.
- layered record `results/stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv2_rq/stage2_metrics/699a24aa....json`
  before any Stage3 score was read.
