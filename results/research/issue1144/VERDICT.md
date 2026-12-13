# Issue #1144 verdict - PREFIX_CHANNEL_CLOSED

The pre-registered gate fails after D1/D2/D3 are fixed:

| gate | observed | pass |
|---|---:|---|
| `reassigned in [0.03,0.10]` | 0.037037 | yes |
| `advantage >=0.02` | -0.015840 | **no** |
| `p <0.05` | 0.784346 | **no** |
| `degree_jaccard <=0.80` | 1.000000 | **no** |
| degree controls nondegenerate | 28 sets | yes |

D1 is fixed (Hungarian alignment; NN agreement 0.129630 vs 0.003906 random),
D2 is fixed (marginal eta 0.0676875; reassignment in window), and D3 is fixed
(signed cost; `|rho|=0.051238`; nondegenerate degree null). The remaining
failure is the mechanism's: its cut advantage is negative and the moved set is
indistinguishable from a control. This closes the Forman/L1 prefix path under
the issue's rule. No re-run, no eta/clip/split/threshold tuning, no training.
