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
