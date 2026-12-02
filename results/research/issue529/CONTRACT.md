# Issue #529 contract — GeoSplitRQ (prefix-only geometry, leaf orthogonal dispersion)

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_geosplit_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `geoalign.py` is the verified
#528 module. Only the readout mechanism and its tests change.

## Root cause targeted
#528's dual full/prefix supervision forced `head(q3) ≈ 0` and left same-(L1,L2) leaves
unseparated; the 4th-code collision slot lost 1,497 rows (graphm3 768). This round
supervises **only the prefix** with the geodesic motif target and adds a scale-free
orthogonal repulsion between continuous leaf residuals inside each (L1,L2) bucket.

## Mechanism (exact)
- Euclidean encoder / RQLayer (incl. L3 Sinkhorn) / decoder unchanged;
  `return_parts` additionally exposes `encoded`.
- `L_geo(prefix = q1+q2, Y_M; c)`: #528 diameter-normalised 4×8 constant-curvature
  geodesic Huber (`delta=1.0`); `alpha` param group `lr = 20·LR`, `weight_decay=0`.
- `leaf = encoded − (q1+q2).detach()`; unit-normalised; bucket mask on the first two
  tokens; `L_leaf = mean(relu(cos)^2)` over same-prefix pairs (0 if none).
- `L_aux = w(t)·[L_geo + 0.5·L_leaf]`, `w: 0 → 0.02` over epochs 501–1000; cold start
  and c=0 are the exact graphm3 path.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; SID gate < 0.40; Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2
archive; one formal run only.
