# Issue #313 — RUN_LOG

## Freeze (2026-11-30)

* issue: #313; body sha `11e1f09e258702dc`; read-only verification of #312's artifacts; no training,
  no Stage3, no Sinkhorn change.
* Scope: run records, the retained final checkpoints (+ aux heads), training logs, frozen labels,
  SID export identity; the 2 % aux-gradient calibration object vs the actual activation; a
  read-only gradient replay on a fixed batch; codebook occupancy / soft-assignment / §89 vector
  measures; evidence limits.

## Results (see VERDICT.md)

* Collision trajectory: e50 0.80/0.75 (pre-aux transient), e500 0.093/0.092 (healthy), e550
  0.999/0.999 (collapsed) — the aux branch activates at epoch 501.
* Final state: L1 distinct codes 1; nearest-code distinct 1; mean max soft 0.99997; quant error
  0.1245/0.1141; effective rank 6.25/6.00.
* Gradient replay at the final state (fixed 2,048-pair batch): native 0.123/0.138, aux
  0.020/0.037, cosine ≈0; the aux/native ratio 0.16–0.26 vs the 2 % budget measured at init.
* Labels are not degenerate: 172 L1 codes, mean 38.7 legal L2, entropy 4.92/6.55 bits.
