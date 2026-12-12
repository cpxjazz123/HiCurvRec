# Issue #1110 - v43 alignment-failure termination review

## Outcome

The v43 repair work is complete, but the pre-registered four-block alignment
condition fails.  The direct mixed-curvature selection direction is stopped.

| item | evidence | status |
|---|---|---|
| Step 0 target/c/scales | `issue1109/calibration/`; SHA `5bbe839d...`, digest `c5b83b04...` | PASS |
| L3-only selection | `RQLayer` enables only level 3; L1/L2 Euclidean | PASS |
| Step 0 target wiring | trainer + `GraphTarget` (seed 42, rank 32, valid 2052) | PASS |
| L3-only c=0 control | bitwise Phase 1 Euclidean selection | PASS |
| four-block alignment | diagonal corr `[0.1605,-0.0783,0.1895,0.1005]`; all residual blocks match target block 3 | **FAIL** |
| candidate tests | 76 passed | PASS |
| 4-rank gloo | `DDP_OK world=4` | PASS |
| Stage2/SID/Stage3/Stage4/R2 | not run | PASS |

## Why the direct direction stops

The L3 residual blocks and Step 0 calibration blocks have no demonstrated
correspondence:

- target block norms are 43x the residual block norms (`1.156-2.006` vs
  `0.0451-0.0462`);
- every residual block's strongest block-norm correlation is with target block
  3, not its diagonal block;
- block 2 diagonal correlation is negative (`-0.0783`);
- corresponding top-4 subspace mean angles are `42.14-46.09` degrees.

`aligned=false`; per the #1109 rule, v43 is historical evidence only and cannot
enter Stage2/SID/Stage3/Stage4/R2.

## Decision

1. Stop the direct four-block mixed-curvature selection direction.
2. Do not try another projection/scale/distance parameter variant.
3. A future attempt must first propose a specific high-level alignment
   hypothesis (for example a learned/derived 4x4 permutation or orthogonal
   Procrustes), with fresh preregistration, first-stage implementation and
   white-box review.
4. No new alignment mechanism is created in this issue; no training or code
   change.
