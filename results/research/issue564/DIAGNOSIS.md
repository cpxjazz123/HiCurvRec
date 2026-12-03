# Issue #564 diagnosis — metric shrinkage in CurvQuantRQ

## Observed failure (#562, fault-free implementation)

`CurvQuantRQ` was implemented without defects: 41 tests, four-rank smoke, and a
complete 1000-epoch four-card run passed.  The SID gate then rejected the export:

| quantity | value |
|---|---:|
| run | `stage2_85da1fe687844fdfb4c712ff35b828c4` |
| three-level collision | `0.96049184` (limit `0.40`) |
| L1 / L2 / L3 unique codewords | `1 / 35 / 102` |
| raw unique SIDs | `389 / 9,922` |
| learned curvatures `c*` | `[0.68889, 0.70013, 0.69057, 0.69248]` |
| `quant_error` | `null` (gate stopped before measurement) |

## Root cause and competing explanations

**H1 (SUPPORTED by the #562 trace): metric-shrinkage shortcut.**  In #562 the
four curvature parameters were optimized through the absolute geodesic
quantization loss.  Positive spherical curvature strictly shrinks the same
endpoint distance, so the optimizer can reduce the loss by pulling all four
blocks positive without improving code assignment.  The observed all-positive
`c*` and L1 collapse to one code are both direct predictions of this shortcut.

**Competing H2 (UNTESTED): the collapse was an optimization/initialization
pathology independent of the curvature objective.**  A zero-curvature warmup
with the same architecture would then still collapse after curvature ramps.

**Competing H3 (UNTESTED): the codebook capacity or the hard assignment caused
the collapse.**  Then freezing the curvature and a zero-curvature start would
not recover L1 occupancy.

## Chosen intervention

Freeze `c*` to the deterministic #550 `curvdiff` calibration and anneal from
exact Euclidean geometry:

$$
c_{\rm eff}(t)=\min(1,t/100)\,c^*,\qquad
c^*=[-0.31871453,0.62221783,0.66094804,0.64508620].
$$

At `t=0` the quantizer is the #501 Euclidean path.  `curvquant.py` is reused
from #562, but `RQLayer` no longer owns a learnable curvature parameter and the
absolute quantization loss cannot backpropagate into curvature.

## Falsifiable predictions

1. **H1:** L1 occupancy at export is greater than one and all three collision
   rates stay below the gate; SID gate `allow=true`.
2. **H2:** if the zero-curvature start still collapses, L1 remains one; the
   gate rejects and Stage3 does not run.
3. **H3:** if capacity/assignment is the cause, freezing curvature leaves the
   collision rate near #562's value.

The gate is evaluated once, after the single frozen Stage2 run.  A rejection is
the issue's stop condition; no retry, seed, or hyperparameter search is run.

## Required evidence

`stage2_metrics/<sid_sha256>.json`, per-layer occupancy, P/N/C,
`l1_hard_er`, `quant_error`, `effective_rank`, calibrated `c*`, and the warmup
audit (`0 -> 0.5c* -> c*`).  Only if `allow=true` may Stage3/Stage4 run.
