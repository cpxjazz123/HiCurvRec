# Issue #589 contract — DualGeoSpecRQ

## Mode

`FROZEN`; candidate target/readout/trainer wiring plus dedicated tests.

## Mechanism

1. Spec target: #579 zero-diagonal signed Ricci spectral coordinates (column
   z-score).
2. Local target: `curvdiff.isotropic_frame(Y*, valid)` with global RMS 1.
3. `w_local = 0.25 min(1, max|c*|)`, `w_spec = 1-w_local`.
4. `head_spec` on `s3`, `head_local` on `sg[s2]+q3`; Huber losses weighted by
   the curvature ratio and the graph ramp.
5. Prefix API added to the frozen model; SID export/inference unchanged.

## Acceptance

1. Dual targets in the npz with identity/digests.
2. Gradient-decoupling test (actual STE behaviour recorded), zero-curvature
   degeneration, #572 regressions, DDP smoke.
3. Stage2/3 frozen protocol; SID admission; Stage4; R2; paired report.
Gate B only after gate A.
