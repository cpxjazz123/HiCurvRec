# Issue #599 verdict — CurvRelGeoRQ

## Result: Stage2 mechanism failure (negative result)

The relational-geometry implementation and its unit tests are complete, but the frozen Stage2
protocol cannot produce a usable SID. Five single-run attempts collapsed to one codebook code:

| run | collision |
|---|---:|
| `stage2_2e43d19bb4ad4dbcb0ebe3f9f2da97a3` | 0.999899 |
| `stage2_d24e67417c6a4713b831fc9428b1e510` | 0.998891 |
| `stage2_812e4134a44f414188b5cc209fe55ae4` | 0.997581 |
| `stage2_168acc86f4c9429f91efb911a75c53f7` | 0.996976 |
| `stage2_d6cf1abbf61841519f4e27451c496000` | 0.994356 |

SID quality returned `allow=false` in every attempt. Stage3 was therefore not started; no
Stage3/Stage4/R2 result is claimed.

## Diagnosis

The teacher pairwise distribution is almost uniform: on the wedge calibration, off-diagonal
distance entropy is `3.98` against a maximum `4.16`, and the mean maximum probability is `0.027`.
With `sigma = Q25`, the KL is minimized by making the student distribution also uniform, which
the encoder achieves by collapsing all quantization vectors. Fixing the off-diagonal softmax,
detaching/clamping the student block RMS, and a raw-coordinate teacher diagnostic did not change
the outcome. This is a mechanism/objective failure under the frozen quantizer, not an SID export
bug.

## Hypotheses

| id | status | result |
|---|---|---|
| H1 cross-bucket/scale mismatch is fixed by relational KL | **REFUTED** | KL collapses the codebooks before Stage3. |
| H2 frozen assignment/decoder is binding | **SUPPORTED** | No relational signal survives the frozen quantizer; SID gate false. |
| H3 zero curvature / tests are faithful | **SUPPORTED** | `curv_relgeo` tests pass; DDP smoke passes. |

## Closing checks
1. Production mechanism implemented: yes.
2. Tests executed: yes (49/56 suites; 4 relational tests; two DDP smokes).
3. Stage2 completed: yes, five attempts; all SID gates `allow=false`; Stage3 not run by design.
4. Infra boundary: FROZEN; no baseline/tools/assets/layers change.
5. Remaining executable work: none within the frozen protocol; the negative result is final.

Evidence: `RUN_LOG.md`, `DIAGNOSIS.md`, `stage2_metrics/*.json`, `stage2_*` run logs.
