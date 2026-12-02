# Issue #532 diagnosis — heavy tails, no curvature signal, and q3 under dual pull

## Phenomenon (verified, same 24,772 rows)
- #528 kept the backbone clean and set the prefix records (L1 13,957 / L2 5,591 /
  L3 3,715) but the 4th-code loss doubled to 1,497 and the trained curvature stayed
  at c≈0 (−0.011..−0.004).
- #529 tried to free q3 with an intra-bucket repulsion and the encoder merged the L1
  partition to 3 codes (2,009 hits).

## Competing explanations
- **A. The median scale is the wrong scale.** `tau_k = [0.414,0.229,0.158,0.142]`
  is 7–20× below the z-score block RMS `sqrt(8)`. After dividing by tau, hot core
  radii reach 100–300, saturating the hyperbolic sinh and the sphere soft clamp, so
  the optimizer cannot move c. The block L2 Huber also over-pulls the hot core by
  sqrt(8) vs per-dimension Huber.
- **B. Pointwise alignment gives no identifiable curvature signal.** Near a matched
  point any constant-curvature manifold is locally flat, so ∂L/∂c ≈ 0.
- **C. Dual full/prefix supervision of all 32 dims forces head(q3)≈0.**
  `audit_loss_prefix 0.083170` vs `audit_loss_full 0.082674` (5e-4 apart) is direct
  evidence; L3|L2 fell from 0.7360 to 0.6645.
- **D. The failure is code capacity, not readout geometry.** Refuted by #528's
  prefix records with the same codebooks.

A predicts that an RMS scale plus asinh compression restores a usable radius range.
B predicts that a curvature loss on held-out motif edges (where the pair distance is
not near zero) produces non-zero, sign-identifiable curvature. C predicts that
block-0-only prefix supervision frees q3.

## Six pre-training questions
1. **Phenomenon:** curvature saturates at zero and the 4th-code slot doubles.
2. **Most likely cause:** A+B+C acting together, all in the readout, not the backbone.
3. **Discriminating evidence:** post-run curvature trajectory (does c leave 0?),
   `audit_loss_block0_prefix` vs `audit_loss_high_full`, and edge curvature.
4. **Causal path:** φ/σ calibration → geodesic target; `L_curv` on motif edges drives
   α by `∂d²/∂c = −w²/3`; block 0 uses 0.75 full + 0.25 prefix, blocks 1–3 only full.
5. **Falsifiable prediction:** if the verified run is ≤2,468 hits, the readout
   geometry (even with a real curvature signal) is insufficient and generation ten
   closes.
6. **Forbidden:** sweeps, seeds, ablations. One frozen run.
