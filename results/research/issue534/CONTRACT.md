# Issue #534 contract — GyroCleanRQ (clean backbone, full-code Gyro-Linear readout)

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_gyroclean_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; the verified #517
`signed_geodesic`/`GyroLinear` math is reused with a per-part frozen tau buffer.

## Mechanism
- Encoder, 3-level RQLayer (L3 Sinkhorn), decoder and `recon_loss + quant_loss` are
  byte-identical to graphm3.
- Readout: `GyroLinear(q1+q2+q3; tau, c)` = `b + Σ_k tau_k ||w_k|| d_{c_k}(q_k/tau_k, ŵ_k)`,
  `c_k = 0.5 tanh(alpha_k)`; only the full code is supervised (no prefix term).
- Tau: per-part RMS of the full-code vectors over the training catalogue, computed
  once at the end of epoch 500 in eval/no-grad, broadcast to all ranks, frozen after.
- Loss: `w(t) · Huber(GyroHead(q) − Y_M, delta=1.0)`; `w: 0→0.02` over 501–1000;
  cold start 1–500 is the exact graphm3 path; alpha group `lr = 5·LR`, wd 0.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; SID gate < 0.40; Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2
archive; one formal run only.
