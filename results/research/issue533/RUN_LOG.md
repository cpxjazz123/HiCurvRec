# Issue #533 run log

## Mode
`FROZEN`; new candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvspec2_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; the #532 mechanism code is reused with
the two audited fixes. The #532 tree and SID are not reused.

## Fixes
- `band_losses` now applies `self.head(codes)` *before* `phi`/geodesic/Huber; training
  and the audit share the same path.
- `edge_geodesic_sq()` returns `euc` (c=0), `curv` (learned c, normalized) and the ratio;
  head meta and summary record all three.

## Tests and smoke
- `pytest tests -q` -> **65 passed** (new: head-gradient, prefix head-row isolation,
  dual edge audit; updated c=0 test through `graph_coordinate_loss(head.head, ...)`).
- Four-rank smoke: `HEAD_MOVED=True`, `DDP_OK world=4 loss=1.95171392 aux=0.92893505
  head_diff=0 curv_diff=0`.

## Provenance
`results/research/issue533/PROVENANCE.json`.

## #532 supersession
#532's stage-2 SID `c0494084...` and its stage-3 run (pid 2559536) are based on the
unwired-readout code; the stage-3 run was stopped and both are superseded by this issue.

## Stage2 formal run (2026-12-03T10:02–10:04)
- dispatch/run `stage2_225ac7602cd14f5ca4ba6e46ca47f095`, four ranks, 1000 epochs,
  exit 0; SID sha256 `0ad42a61b3d282d096f46080ab2f1be01c05b2c6b4c68cc1ccea92554975e1c9`;
  trainer collision **0.057952** == export; layered `l3_collision` 0.058053;
  occupancy 241/255/256; `max_collision_bucket = 21`.
- curvature `c = [-0.2849, -0.0363, ...]`; **edge audit now dual**:
  `euc [1.01879, 0.11315, 0.12390, 0.09991]`,
  `curv [1.01615, 0.11312, 0.12390, 0.09987]`,
  ratio `[0.99741, 0.99982, 0.99995, 0.99953]` — the curvature effect is real and
  concentrated in band 0.
- `audit_loss 0.027908`, block0-prefix 0.020955 < high-full 0.030352 (q3 is freed),
  swap 2.972e-4; rank diffs 0.0.
- SID gate: allow=true, no warnings (collision 0.0581, quant_error 0.0660,
  effective rank 5.39).

## Stage3 started
- variant `TIGER_2018_graphm3_curvspec2_rq`; four ranks, pid 2816278.

## Stage3 same-run trace (2026-12-03T10:02:38 run, 24,772 rows)
- **2,166 hits, test_R@10 = 0.08743742935572421**, R@5 = 0.06935249475213952.
- first failures L1/L2/L3/full = 11,025 / 8,774 / 1,883 / 924; survivors
  13,747 / 4,973 / 3,090; L2|L1 0.3618, L3|L2 0.6214; `er = 17.293`.
- paired: graphm3 −302 (−1.219 pp), #528 −52 (−0.210 pp), #529 +157,
  base_rq +73, R2 163 −384, R2 123 −400.
- the 4th-code loss falls to 924 (vs #528 1,497) but L3|L2 collapses; net below
  graphm3; Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`.
- R2: `r2:genrec/231/` (52 files, 24 recall keys).
