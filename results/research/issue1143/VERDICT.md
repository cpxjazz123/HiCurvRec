# Issue #1143 verdict - PREFIX_CHANNEL_CLOSED

The pre-registered gate fails on all four conditions:

| gate | observed | pass |
|---|---:|---|
| `reassigned in [0.03,0.10]` | 0.146199 | no |
| `advantage >= 0.02` | -0.011084 | no |
| `p < 0.05` | 0.726062 | no |
| `degree_jaccard <= 0.80` | 1.000000 | no |

Under the issue's three-branch rule, this closes the Forman/L1 prefix channel.
The result is not due to M1 or M2: the solver is exact one-pass pair swap and the
cost model is independent. The observed cut rises, the reassignment exceeds the
upper bound, and the moved set is indistinguishable from degree-matched controls.

No re-run, no `eta`/clip/split/threshold tuning, no Stage2/SID/Stage3, and no
new training. Future work must move outside the RQ-VAE prefix path with a new
contract and authorization.
