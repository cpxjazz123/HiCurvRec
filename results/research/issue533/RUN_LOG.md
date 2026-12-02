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
