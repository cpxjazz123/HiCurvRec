# Issue #539 contract — DualGyroIsoRQ

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_dualgyroiso_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. Only the encoder tail `128→32` and the
decoder head `32→128` become `GyroIsoLinear`; the RQLayer (incl. L3 Sinkhorn), the
Euclidean remainder of both MLPs, the rigid linear head and full-code Huber stay as #488.

## Mechanism
- Encoder: `GyroIsoLinear(128→32, 4×32)` with curvature group `c_enc`.
- Decoder: `GyroIsoLinear(32→128, 4×8)` with an independent group `c_dec`, followed by
  the frozen Euclidean MLP remainder.
- Each end: per-sample 4-block RMS `s_i`, curved output `u_curv`, exact rescaling
  `y = b + (||u_euc||/||u_curv||) u_curv`, hence `||y - b|| ≡ ||u_euc||`.
- `CurvBank` holds `alpha_enc` and `alpha_dec`; one optimiser group at `5·LR`, wd 0.
- `saved_curvatures` on both ends and `curvature_bank` in the checkpoint keep the frozen
  export path identical.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords.npz 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, seed 42, 1000 epochs; SID gate < 0.40; Stage3
150/seed42/beam20 same-run trace; Stage4 PASS; R2; one run.
