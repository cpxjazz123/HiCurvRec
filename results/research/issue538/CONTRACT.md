# Issue #538 contract — GyroIsoEncRQ

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_gyroisoenc_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. Only the final encoder projection is a
`GyroIsoLinear(128→32)`; the prefix, RQLayer (incl. L3 Sinkhorn), decoder, rigid linear
head and full-code Huber stay as in #488.

## Mechanism
- `s_i = sqrt(mean_k ||h_i^(k)||² + 1e-12)`, `h~_i = h_i / s_i` (per sample).
- `u_euc = h Wᵀ`; `u_curv = s_i Σ_k ||w_k|| d_{c_k}(h~_k, ŵ_k)`,
  `c_k = 0.5 tanh(α_k)`, exact #517 signed geodesic.
- `z = b + (||u_euc||₂ / ||u_curv||₂) · u_curv`, so `||z − b||₂ ≡ ||u_euc||₂`.
- No tau calibration. `c=0` or `cold_curvature=True` returns `F.linear` bitwise.
- `CurvBank.alpha` is the only new parameter group (`lr = 5·LR`, wd 0); the tail is in
  DDP; `saved_curvatures` and `curvature_bank` are persisted for the frozen export path.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords.npz 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, seed 42, 1000 epochs; SID gate < 0.40; Stage3
150/seed42/beam20 same-run trace; Stage4 PASS; R2; one run.
