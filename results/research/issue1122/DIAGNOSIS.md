# Issue #1122 diagnosis / pre-run admission

## Target problem

The prior v49 target was degenerate because its top-64 heat subspace was 235
zero modes; v50 separates zero modes and selects the top-64 **nonzero** modes.
This run tests whether that curvature-dependent target improves the Stage3
reciprocal outcome relative to the frozen Phase 1 reference.

## Competing explanations inherited

- H1: v49 zero-mode selection caused curvature-independent targets — SUPPORTED
  by #1120.
- H2: nonzero-mode filtering restores a curvature-dependent operator — SUPPORTED
  at operator level by #1121 (weights `0.2418..0.9927`).
- H3: zero-mode component means must be active to protect L1 — INCONCLUSIVE;
  v50 keeps zero weights in `H_t` but the active rank-32 target uses nonzero
  modes.
- H4: v50 improves Stage3 full/L1 over the 2,136 / 11,604 Phase 1 reference —
  to be tested by this run.

## Six admission questions

1. **Problem:** Does the v50 nonzero-mode heat target improve `full/L1`?
2. **Evidence:** v49 zero-mode degeneracy (#1120); v50 nonzero weights and
   zero/nonzero counts (#1121).
3. **Mechanism:** active top-64 nonzero modes are filtered by curvature-derived
   `t`; zero modes remain in `H_t`.
4. **Substantive difference:** v49 selected zero modes; v50 selects nonzero
   modes and has measured curvature-dependent weights.
5. **Metric:** Stage3 full hits, L1/L2/L3, collision/occupancy; main threshold
   `full > 2,136`.
6. **Knowledge if negative:** whether component means must be active; next
   hypothesis is component-wise heat/zero-mode active term, not parameter tuning.

## No tuning

No seed/gain/t/alpha/step-size scan. Single run; negative result is recorded,
not retried.
