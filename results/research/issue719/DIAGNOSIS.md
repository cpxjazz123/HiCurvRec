# Issue #719 diagnosis — baseline calibration

## Observation

`#716` Stage3: 2,115 / 24,772 (R@10 0.0853787). The gate `S(recip)=2,162`
comes from a single frozen baseline run (2,132) plus a fixed +30. The gap is
47 hits, below the 50-hit threshold used to decide "calibrate the baseline
before calling the candidate negative."

## Competing explanations

- H1: the single baseline run is low; repeated same-config runs would raise
  `baseline_ref` and therefore `S(recip)`.
- H2: the single baseline is representative; the three-run maximum stays near
  2,132 and #716 remains below the new gate.
- H3: Stage3 itself is noisy enough that a 47-hit gap cannot be interpreted
  without a baseline range.

## Evidence plan

Three complete same-config baseline runs (Stage2 → Stage4 → R2) with the
frozen source and seed 42. The issue explicitly authorizes exactly this
repetition; no candidate is retrained.

## Six questions

1. **Problem:** the recip gate is based on an uncalibrated single baseline.
2. **Evidence:** #716 is 47 below S, and the baseline has one run only.
3. **Mechanism:** repeated runs measure the baseline's run-to-run span.
4. **Difference:** this is calibration, not a mechanism change.
5. **Metric:** three test hit counts; new baseline = max, new S = max + 30.
6. **If negative:** #716 stays below the new gate and the next recip expert
   mechanism Issue is created.
