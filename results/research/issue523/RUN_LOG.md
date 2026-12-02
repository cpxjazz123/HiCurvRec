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

## Stage3 started
- variant `TIGER_2018_graphm3_hiercurv2_rq`, SID gate: collision 0.073473, quant_error 0.06207,
  effective rank 4.179, `allow=true`; four ranks, pid 3052393.

## Stage3 same-run trace (2026-12-03T05:26:27)
- 24,772 rows: **2,316 hits, R@10 = 0.0934926529953173**.
- first failures L1/L2/L3/full = 11,400 / 8,921 / 1,397 / 738; survivors
  13,372 / 4,451 / 3,054; conditional L2|L1 0.33286, L3|L2 0.68614;
  `er = 0.102898 / 0.007659 = 13.435`.
- paired: graphm3 -152 (-0.614 pp), #522 +19 (+0.077 pp), #517 -64 (-0.258 pp),
  base_rq +223 (+0.900 pp), R2 163 -234 (-0.945 pp), R2 123 -250 (-1.009 pp).
- curvature: 500 per-epoch rows (501-1000); final prefix mean 0.02492, 66.6% positive,
  `c3 = [0.00288, 0.01050, 0.03475, 0.01400]`, Ricci Pearson 0.3500 / Spearman 0.3205.
- non-Euclidean audit: `audit_loss 0.0451188`, swap `6.3673e-5`, `field_max_rank_diff 0.0`.

## Stage4 and archive
- `stage4_audit`: `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/issue523/stage4_audit.json`).
- R2: `r2:genrec/223/` (57 files, 24 recall keys), log `r2_upload.log`.
