# Issue #542 contract — GyroComposeRQ

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_gyrocompose_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. The encoder MLP, RQLayer (incl.
VQLayer, L1/L2 argmin, L3 Sinkhorn, KMeans, STE), decoder MLP and rigid linear head stay
Euclidean; `RQLayer.forward` only gains an optional `return_levels` keyword whose default
behaviour is unchanged.

## Mechanism
- `q_euc = q1 + q2 + q3`, `s = per-sample block RMS of q_euc`.
- Per block (`4×8`, signed `c_k = 0.5 tanh(alpha_k)`):
  `a_l = exp_0^{c}(q_l / s)`, `m12 = a1 ⊕ a2`, `m123 = m12 ⊕ a3`,
  `u = s · log_0^{c}(m123)` with Möbius gyro-addition.
- `q_gyro = (||q_euc|| / ||u||) u`; cold or `c=0` reduces to `q_euc`.
- `CurvBank.alpha` is the only new parameter group (`5·LR`, wd 0), DDP-synchronised;
  `saved_curvatures` + `curvature_bank` persist for the frozen export path.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords.npz 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, seed 42, 1000 epochs; SID gate < 0.40; Stage3
150/seed42/beam20 same-run trace; Stage4 PASS; R2; one run.
