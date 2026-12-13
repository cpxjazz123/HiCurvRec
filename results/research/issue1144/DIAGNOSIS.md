# Issue #1144 diagnosis - v59c

## D1 fixed: labels and centroids aligned

The independent KMeans center index is now Hungarian-matched to the Phase 1 L1
codebook center index before any cost is computed. The permutation has 256
unique entries; the aligned fit nearest-neighbor agreement is `0.129630`
versus `1/256 = 0.003906` random. The earlier arbitrary-index mismatch is gone.

## D2 fixed: eta on the swap scale

`eta` is now the median nonzero `delta_dist` divided by the median nonzero
`delta_cut` on crossing eval edges:

- `eta=0.0676875188`;
- `delta_dist` median `0.0676875188` (165 samples);
- `delta_cut` median `1.0` (53 samples).

The observed reassignment is `38/1,026 = 0.037037`, inside the pre-registered
window, so the eta scale is no longer outside the decision boundary.

## D3 fixed: signed orthogonal cost

`c=exp(clip(z,-3,3))` preserves sign: positive curvature is expensive to cut,
negative curvature is cheap. `|rho(c, d_i+d_j)| = 0.051238 <= 0.3`; the hard
gate passes. The previous absolute value had `rho=0.320686`.

## Result

- Observed cut `3,874.618947 -> 3,866.127604`, reduction **0.002192**.
- Reassigned `38/1,026 = 0.037037`; `passes=1`.
- Global controls: cut mean `0.006623`, max `0.018031`, p `0.925125`.
- Degree controls: cut mean `0.002551`, max `0.004948`, p `0.643927`;
  `28` distinct moved sets (nondegenerate).
- Pooled `p=0.784346`; advantage **-0.015840**.
- Moved-set Jaccard: global `1.0`, degree `1.0`.

| gate | observed | pass |
|---|---:|---|
| reassigned `[0.03,0.10]` | 0.037037 | yes |
| advantage `>=0.02` | -0.015840 | no |
| pooled `p <0.05` | 0.784346 | no |
| degree Jaccard `<=0.80` | 1.000000 | no |
| degree controls nondegenerate | 28 sets | yes |

## Interpretation

With D1/D2/D3 fixed the null is no longer degenerate and the observed
reassignment is stable, but the curvature cut still has **negative advantage**
and is not separable from the controls (moved-set Jaccard 1.0). This is the
issue's pre-registered `PREFIX_CHANNEL_CLOSED` branch. The result is a valid
closure under the fixed design, not a claim that every possible curvature
mechanism is uninformative.
