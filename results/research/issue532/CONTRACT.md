# Issue #532 contract — CurvSpecRQ (robust curvature calibration, spectral bands)

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvspec_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `geoalign.py` is the verified
#528 geodesic module. Only the readout mechanism and its tests change.

## Root cause targeted
#528 saturated curvature at c≈0 because the median scale made hot radii 100–300 and
pointwise alignment gives no ∂L/∂c; its dual full/prefix 32-dim supervision forced
head(q3)≈0. This round uses an RMS scale with asinh compression, a curvature loss on
held-out motif edges, and band-decoupled alignment.

## Mechanism (exact)
- `sigma_k` = RMS of band k over valid motif nodes (z-score blocks ≈ sqrt(8)).
- `phi_k(x) = asinh(|x|/sigma_k)/(|x|/sigma_k) * x/sigma_k`, Taylor branch at 0.
- `L_curv = 1/4 sum_k mean_edges d~²_{c_k} + 1e-3/2 sum alpha²` on 4,096 motif edges
  sampled weight-proportionally with seed 42; only alpha receives gradient.
- Spectral bands: block 0 = 0.75 full + 0.25 prefix; blocks 1–3 full only; total
  block weight 1 per band, averaged over 4. Huber delta 1.0, scale sigma/sqrt(8).
- `aux = w_epoch * align + 0.05 * L_curv`; cold start 1–500 exact graphm3; alpha lr
  5e-3, wd 0; head lr 1e-3, wd 1e-4; four-rank broadcast/all-reduce.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; SID gate < 0.40; Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2
archive; one formal run only.
