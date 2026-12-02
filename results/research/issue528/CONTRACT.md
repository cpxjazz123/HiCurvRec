# Issue #528 contract — GeoAlignRQ (clean Euclidean backbone, dual-scale Riemannian readout)

## Mode
`FROZEN`. Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_geoalign_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. Only the readout mechanism and its
tests are added; paths, launcher, SID export and frozen hyperparameters stay framework-owned.

## Root cause this round targets
Six verified curvature variants lost hits exactly where they edited the Euclidean
RQ-VAE backbone (VQ distance, residual operator, decoder first layer, RQ entry scale).
Curvature itself was verified correct. This round keeps `encoder`, `RQLayer` (incl. L3
Sinkhorn), `decoder`, `recon_loss + quant_loss` byte-identical and moves the geometry to
the readout only.

## Causal path and falsifiable prediction
- `u_full = head(q1+q2+q3)` and `u_12 = head(q1+q2)` regress the frozen motif target
  `Y_M` under a diameter-normalised Riemannian geodesic distance with 4×8 learned-signed
  curvatures; gradients reach the encoder/codebooks only through the existing STE.
- Prediction: prefix survival and/or the 4th-level collision loss improve over `graphm3`
  (2,468 hits; L1 12,501; L2 4,397; L3 3,236; slot loss 768).
- Refutation: a verified zero-defect run ≤ 2,468 hits closes the generation.

## Mechanism (exact)
- 4 parts × 8 dims; `c_k = 0.5 tanh(alpha_k)`, `alpha` init 0, own param group
  `lr = 5·LR`, `weight_decay = 0`.
- `tau_k = median(||Y_{M,k}||_2)` over valid motif nodes, frozen.
- Distance `d_c` in the dimensionless tangent scale with three branches:
  `c < -1e-6` all-negative-exponent hyperbolic identity; `c > +1e-6` 4th-order soft-clamped
  sphere (`beta = 1.35`); `|c| ≤ 1e-6` exact first-order `sqrt(max(e² - c w²/3, eps²))`.
- Diameter normalisation on 4,096 frozen reference pairs (seed 42): `D_k(0)/D_k(c)`.
- Loss: `1/4 Σ_k Huber(τ_k/√8 · d̃, 0, δ=1)`, full and prefix (`λ_pre = 0.25`), warm ramp
  0→0.02 over epochs 501–1000.
- Zero-curvature collapse: `c=0` → `d = ||u-v||`, and the small-error loss equals the
  element-wise Huber to 1e-6.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`, `motif_tri_coords 25cc820c...` (digest `48869ef8...`).
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no early
stop; SID gate < 0.40; Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2 archive;
one formal run only.
