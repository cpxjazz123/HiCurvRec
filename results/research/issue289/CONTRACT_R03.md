# Issue #289 — R03 contract

* Tree: `stage2_RQ-VAE/TIGER_l1_enc_l1l2_rq/` (R02's tree + the L2 supervision; R02 archived).
* The single main change: `_pair_terms` evaluates the L2 codeword (`hard_level_embedding(..., LEVEL+1)`)
  and adds the same distance-ranking hinge on the same pairs and margin; the L2 codebook gets its own
  calibrated budget (`PAIR_BUDGET_CODEBOOK_L2 = 0.10` of its own reconstruction gradient, the same
  derivable rule as the L1's). The encoder receives the scaled straight-through path from both hinges
  (its budget remains 2 % of its own recon gradient, measured over the total pair loss).
* The forward values are bit-exact hard codewords at L1 and L2; the calibration is `pair_calibration`
  (the three βs and their measured budgets) on the real training batches.
* Frozen: the pair index, the margin 0.2, the ramp 200, the groups 64, the protocol, seed 42, the
  3000-epoch budget, the 768/32/three-level 256-code SID, no Stage3.
* Acceptance thresholds unchanged: P > 0.08097285816257246, N < 0.008752316503966327,
  C < 0.1511367795989751.
