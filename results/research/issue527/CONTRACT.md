# Issue #527 contract — IsoCurvRQ (prefix-curved / leaf-Euclidean, drift-free scale)

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_isocurv_rq`, copied from the
graphcoord/graphm3 baseline plus the sixth-generation chart. Paths, launcher, SID export
and frozen hyperparameters remain framework-owned.

## Mechanism
- Native Euclidean `VQLayer` stack (L3 keeps Sinkhorn) and native decoder MLP unchanged.
- `u = f_c(h)`; L1/L2 quantized in the chart space (`q1`, `q2`); exact inverse
  `h12 = f_c^{-1}(q1+q2)`; L3 residual `r3 = h - h12` in the **original Euclidean space**;
  `q3 = VQ3(r3)`; `h_hat = h12 + q3`; decoder on `h_hat`.
- Quant loss = mean of the three native VQ losses; L3 commitment acts on `r3`; STE flows
  to the encoder through `h_hat`.
- Readout: `u_full = f_c(h_hat)` against `Y_curv = f_c^Y(Y_M)` with `F.huber_loss(delta=1)`.
- `get_indices` executes the same prefix/pullback path.
- Scale: epoch 500 calibrates both sides; latent scale is re-calibrated every 25 epochs
  (525..975, not 1000) in eval mode, rank 0 + broadcast; target scale stays frozen.
- Numeric note: the published 64-point midpoint grid under-resolves the heavy tail at
  c≈0.4 (2.1% energy bias), so `gamma` uses a 1024-point midpoint quadrature on the same
  frozen radius distribution; the 64-point grid/base fields are still recorded.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...`. Four ranks, 1024/rank, global
4096, 1000 epochs, seed 42, KMeans random_state=42, no early stop; SID gate < 0.40;
Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2 archive; one formal run only.
