# Issue #289 — R01 contract

* Tree: `stage2_RQ-VAE/TIGER_l1_encb_rq/` (from the #287 R1 form; the #274 curvature sampling, the
  frozen protocol, the distance-ranking hinge unchanged).
* Mechanism: `pair_rank_loss.py::scaled_ste_q(c1, z, beta_c, beta_e)`; the trainer's `_pair_terms`
  now evaluates the encoder on the same item catalogue and routes `βe` to it.
* Calibration: `_calibrate_module_scales` — per-module 2 % budgets on the real batches; recorded as
  the `pair_calibration` event (the deltas against #287 R3: the encoder's weighted budget 0.0185 % → 2 %).
* The frozen constants: `PAIR_BUDGET=0.02`, `PAIR_MARGIN=0.2`, `PAIR_GROUPS=64`, `PAIR_RAMP_STEPS=200`,
  `LEVEL=0`, seed 42, the 3000-epoch budget.  The 32-dim bottleneck at the L1 input is unchanged
  (otherwise the SID changes and the #277 comparison is invalid); the encoder's d=768 output is
  unchanged; the behavioural gradient reaches the encoder's parameters through the scaled STE only.
* Evaluation: the checkpoint-bound export → the frozen #277 evaluator on the 57,439 validation rows;
  the acceptance gates are the frozen #288/#289 thresholds (P > 0.08097285816257246,
  N < 0.008752316503966327, C < 0.1511367795989751), no threshold change.
* Tests: the r1 known-answer suite + `tests/test_encoder_route.py` (the forward bit-exactness, the two
  scaled paths, the encoder's βe, the invalid scales) + the mutation harness M1–M11 (the encoder
  starvation, the β swap and the soft forward are the new, routing-specific ones).
