# Issue #537 contract — GyroEncRQ

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_gyroenc_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. Only the final encoder projection
changes; `RQLayer` (incl. L3 Sinkhorn), the Euclidean decoder, the linear readout, the
full-code Huber and the SID export protocol stay as in #488.

## Mechanism
- `encoder = prefix(768→512→256→128, ReLU) + GyroLinear(128→32, 4×32)`.
- `z_j = b_j + Σ_k τ_k ||w_{j,k}|| d_{c_k}(h_k/τ_k, ŵ_{j,k})`,
  `c_k = 0.5 tanh(α_k)`, `α(0)=0`; exact #517 signed geodesic.
- `τ_k`: RMS of the 128-dim encoder feature block k over the catalogue, computed once
  at the end of epoch 500 on rank 0, broadcast, frozen afterwards.
- Cold start 1–500 is `F.linear` with the #488 initialization RNG stream; warm
  501–1000 trains the tail and `bank.alpha` (`lr = 5·LR`, wd 0), with the whole
  encoder inside DDP and the bank synchronized manually.
- Training, periodic evaluation, audit and `get_indices` SID export all pass
  `curvatures=bank.curvatures(), cold_curvature=False` after epoch 500.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords.npz 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, seed 42, 1000 epochs; SID gate < 0.40; Stage3
150/seed42/beam20 same-run trace; Stage4 PASS; R2; one run.
