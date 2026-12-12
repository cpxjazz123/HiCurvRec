# Issue #1105 — v41 graph-construction cancellation and curvature self-check

## Finding

#1104 implemented a pure graph-construction mechanism:

- `A_union = B + B^T`; union 230,728 edges (forward 118,942; reciprocal 7,156)
- `T_union` digest `2d785ec6...` vs Phase1 `49c1d01c...`
- 68 tests, DDP gloo, `model/*.py` 4/4, codebooks 256; no Stage2/Stage3

**Mechanism-curvature self-check FAILS**: there is no `c/g`, no `K_geo`, no
issue729 pure-manifold calibration, and no curvature operator/target/loss.  It is
a pure graph-construction variant, not a curvature mechanism.

## Audit

- v41 implementation/tests are historical only; **not a mechanism candidate**,
  not for white-box review, and not authorized for Stage2/Stage3.
- Process defect: implementation continued after the cancellation comment; it
  must not be reused.
- State: edge-weight 0/5; capacity invalid; graph construction invalid; valid
  5/5 positives **0/5**.

## Decision

1. Every new mechanism must genuinely use curvature (`c/g`, `K_geo` or an
   equivalent curvature structure) and test zero-curvature degeneracy.
2. No edge-weight, capacity, or pure graph-construction variants; no
   union/directed/threshold/size scans.
3. 5/5 campaign paused.  The next attempt must be a curvature-related,
   non-parameter high-level hypothesis, with a new first-stage implementation
   and white-box review.
4. If no such curvature hypothesis exists, terminate and archive the 5/5
   campaign.
5. Process rule: a mechanism failing the curvature self-check must not enter
   implementation or execution.
