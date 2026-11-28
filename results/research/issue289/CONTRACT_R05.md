# Issue #289 — R05 contract

* Tree: `stage2_RQ-VAE/TIGER_l1_enc_sa_rq/` (R04's tree + the same-anchor index; R04 archived).
* The single main change: the pair construction (the same-anchor index, 40,835 groups) with its
  frozen L1-scale margin 0.00643804669380188; the hinge form, the per-module STE budgets (10 %/2 %),
  and the bucket-population weighting (the anchor's population) are R04's.
* The anchor-based contrast: both the positive and the negative pair start at the anchor, so the frozen
  pair form evaluates `d(q_a,q_pos) < d(q_a,q_neg)` without another loss term.
* Frozen: the ramp 200, the groups 64, the protocol, seed 42, 3000 epochs, 768/32/three-level 256-code
  SID, no Stage3.
* Acceptance thresholds unchanged: P > 0.08097285816257246, N < 0.008752316503966327,
  C < 0.1511367795989751.
