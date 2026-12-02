# Issue #533 contract — CurvSpecRQ v2 (shared readout wired, dual edge audit)

## Mode
`FROZEN`. New candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvspec2_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; the #532 mechanism code is reused
with the two fixes below. The #532 directory and SID are not reused.

## Fixes (no new hyperparameters)
1. `band_losses(codes, target_phi, valid)` first applies `prediction = self.head(codes)`
   and only then `phi`, the diameter-normalized geodesic distance, the Huber loss and
   the band weights. Training and the audit both go through the same path.
2. `edge_geodesic_sq()` returns `euc` (c=0), `curv` (learned c, normalized distance) and
   their ratio; the head meta and summary record all three.

## Unchanged mechanism (as #532)
RMS `sigma`, asinh `phi`, 4,096 weight-sampled motif edges, `edge_curvature_loss` with
`MU_ALPHA=1e-3` isolated to `alpha`, `CURV_WEIGHT=0.05`, block 0 = 0.75 full + 0.25
prefix, blocks 1–3 full only, total block weight 1, alpha lr `5·LR` wd 0, backbone
byte-identical to graphm3, cold start 1–500 exact baseline.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; SID gate < 0.40; Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2
archive; one formal run only.
