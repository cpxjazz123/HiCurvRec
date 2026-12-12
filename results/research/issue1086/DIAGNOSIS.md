# Issue #1086 diagnosis - m4 v1 transfer (implementation only)

## Phenomenon

`#1085` kept the v36 recipe (v26 two-scale L1 prior + L3 curvature-neighbourhood
bias) as **POSITIVE (weak)** on recip: full 2,142 vs Phase 1 2,136, L1 13,141,
L2 4,723, L3|L2 0.6566 (still below Phase 1 0.7471).  The result is a six-hit
margin, so it does not establish that the recipe transfers to another motif.

## Competing hypotheses

| id | statement | status before this issue |
|---|---|---|
| H1 | The recipe is motif-agnostic: the same L1 prior + L3 bias improves m4 while preserving L1/L2. | UNTESTED |
| H0 | The v36 gain is specific to recip; m4's de-chorded 4-ring geometry will not reproduce it. | UNTESTED |
| H2 | The L3 bias is the active part; the v26 L1 prior only preserves L1/L2. | UNTESTED |

## Evidence already available

- m4 Phase 1 baseline: full 2,021, target `issue495/motif_sq_coords.npz`, digest
  `b361d940...`, valid 9,755, effective rank 31.42 (issue #1016 lineage table).
- v36 result and exact layer hits are in `results/research/issue1085/`.
- m4 calibration `issue553/motif_m4_curvdiff_coords.npz` has curvatures
  `[0.060445, 0.308802, 0.069431, 0.515110]`, all positive/negative finite and
  block scales in `[0.9464, 0.9891]`; no re-fit is performed here.

No m4 result exists yet, so the only admissible conclusion before the later
pilot is `UNTESTED`; this issue implements, it does not train.

## Why the mechanism can act on the stated root cause

- L1 prior: additive graph-derived cost bias on `vq_layers[0]`, computed from
  the frozen Phase-1 m4 target and the canonical undirected graph; it changes
  only code selection at L1.
- L3 bias: `ctx_i` is the weighted mean of `T_on` over the m4 curvature kernel
  neighbourhood; the additive bias changes only `vq_layers[2]` distances.
- Both are gated by one scalar `gate`; `g=0` or all-zero curvatures leaves the
  Phase-1 path bitwise.

## Six pre-training questions

1. **Problem:** does the recip-positive v36 recipe transfer to m4 without
   changing the frozen Phase-1 target?
2. **Evidence:** v36 full +6 and L1/L2 gains; m4 has an independent Phase-1
   target and calibration; transfer is not established.
3. **Why this mechanism:** it preserves the Phase-1 target and changes only the
   L1/L3 cost matrices, the same causal path that produced the recip result.
4. **Difference from prior failures:** it uses the m4 `issue553` calibration and
   m4 target, not recip #729/#956; no residual loss, no post-hoc.
5. **Metric:** later pilot: full > 2,021, L1/L2 not below Phase 1, L3|L2
   improves.  This issue only verifies implementation and g=0 bitwise.
6. **Knowledge if negative:** if m4 is negative, the recipe is motif-sensitive;
   stop m4 and diagnose by layer instead of implementing wedge/ffl/m3.

## Low-cost verification used here

- Build the g=0 and g=0.1 targets once; verify g=0 is bitwise Phase 1.
- Verify the m4 kernel is positive, symmetric, zero-diagonal, and active.
- Install/remove both wrappers and check layer placement and state-dict behavior.
- No Stage2/SID/Stage3/Stage4/R2 and no training.
