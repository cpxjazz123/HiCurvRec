# Issue #1087 diagnosis - m4-v1 pilot

## Phenomenon

The v36 recipe (v26 two-scale L1 prior + L3 curvature-neighbourhood bias) was
**POSITIVE (weak)** on recip: full 2,142 vs Phase 1 2,136, with L1 13,141 and
L2 4,723.  The margin is six hits, so the transfer question is open.  The m4
implementation (#1086) is bitwise Phase 1 at `g=0`; its pilot is the first m4
test of the recipe.

## Competing hypotheses

| id | statement | status before run |
|---|---|---|
| H1 | The recipe transfers to m4 and improves full while preserving L1/L2. | UNTESTED |
| H0 | The v36 gain is recip-specific; m4 will not improve. | UNTESTED |
| H2 | The L3 bias is the transferable component; the L1 prior mainly preserves L1/L2. | UNTESTED |

## Evidence before training

- m4 Phase 1: full **2,021**, L1 10,360, L2 3,345, L3 2,527, L3|L2 0.7555
  (recomputed from the archived Phase 1 decode trace).
- Stage2 implementation is `f4fd219a69`; g=0 target digest `b361d940...`.
- m4 calibration and target SHA are frozen in `target_identity.json`.

## Six pre-training questions

1. **Problem:** does the recip-positive recipe transfer to m4?
2. **Evidence:** v36 full +6 and L1/L2 gains; no m4 run yet.
3. **Mechanism:** L1 additive cost bias and L3 neighbourhood bias change only
   code assignment; Phase 1 target/readout is untouched.
4. **Difference from prior m4 attempts:** this is the first m4 run with the
   combined v26+L3 recipe and the m4 #553 calibration; no residual loss.
5. **Metric:** full > 2,021; L1/L2 not below Phase 1; L3|L2 improves.
6. **Knowledge if negative:** m4 stops; the recipe is not transferable and
   layer diagnostics replace further motif implementations.

## Acceptance update (owner comment 2026-12-12T05:56Z)

Stage3 acceptance is **`test_final.layer_hits` only**.  Trace, predictions,
`rank_mismatches` and full trace are explicitly not required; `GENREC_COUNT_ONLY=1`
is allowed.  This issue therefore uses count-only Stage3.
