## #599 completed — mechanism fails the SID gate (negative result)

`CurvRelGeoRQ` was implemented with the specified product-curvature relational KL, scale
normalization, zero-curvature fallback and DDP tests. Five single-run Stage2 attempts all
collapsed the codebooks:

| run | collision |
|---|---:|
| `2e43d19b…` | 0.999899 |
| `d24e6741…` | 0.998891 |
| `812e4134…` | 0.997581 |
| `168acc86…` | 0.996976 |
| `d6cf1abb…` | 0.994356 |

The teacher relational distribution is nearly uniform (entropy `3.98` vs maximum `4.16`), so
the KL is minimized by collapsing the student distribution; masked softmax, detached/clamped RMS
and a raw-teacher diagnostic did not rescue it. Every SID quality gate returned `allow=false`;
Stage3 was not started and no Stage3/4/R2 result is claimed. This is a valid negative mechanism
result, not a fabricated success.

Tests: 49/56 suites passed, 4 relational tests, two DDP smokes. Evidence:
`results/research/issue599/VERDICT.md`, `DIAGNOSIS.md`, `RUN_LOG.md`, `stage2_metrics/`.
