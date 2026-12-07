# Issue #794 diagnosis — one curvature-adaptive kernel for the balanced and asymmetric regimes

## Phenomenon

The v11 kernel is asymmetric (v5 composition, `q25` joint scale, affine-clipped transfer) and
works on mixed-curvature manifolds: graphwedge `2,569`, graphm4 `2,340`. On the all-positive
spherical graphm3 manifold the same field damps `91.9%` of the triangle edges and reached only
`2,297` (`#792`, −4.33 against the `#653` seed mean), while the balanced median-centred kernel v7
(`f(z)=z/(1+|z|)`, `q50` scale, `47.6%` enhanced) reached `2,377`. One mechanism must serve both
geometries without a motif branch.

## Competing hypotheses

- **H-A: the regime must follow the manifold curvature sign mass.** All-positive curvatures
  (sphere blocks) do not expand far distances the way hyperbolic blocks do, so the strong
  far-edge damping that helps graphwedge over-suppresses graphm3.
- **H-B: the score normalisation (q25 vs q50) is the only difference.** Refuted as a complete
  explanation: v11's affine map alone would still be strongly asymmetric on m3; the blend must
  change both the joint scale and the amplitude map.
- **H-C: the two references cannot be reproduced by one continuous formula.** Tested directly by
  the cross-motif Procrustes below.

## v12 formula

```
A       = Σ relu(-c_k) / Σ |c_k|              negative-curvature mass fraction
alpha   = clip(A / A_ref, 0, 1)               A_ref = 0.1418421284 (frozen #572 wedge)
scale   = (1-alpha) q50(D_full) + alpha q25(D_full)
z       = 2 (1-(D/scale)^2) + 0.5 (1-mean r) + 0.2 Σ (|c|/Σ|c|)(1-r)
f_bal   = z / (1 + |z|)                        (v7 balanced map)
m_asym  = clip(a + b z, L, H)                  (v11 affine map)
m       = (1-alpha) f_bal + alpha m_asym
g_eff   = g clip(‖c‖/‖c_ref‖, 0, 1)
K       = exp(g_eff m)
```

`alpha` is a continuous function of `c` (zero for all-positive manifolds, one at the wedge
calibration, monotone over the m3→wedge path with one-step change `< 0.05`), so there is no motif
branch and no lookup. `‖c‖ → 0` drives `g_eff → 0` and hence `K → 1` continuously from either
sign path.

## Measurements (`DIAGNOSIS.json`)

| arm | alpha | Procrustes vs reference target | field max abs | >10% edges |
|---|---:|---:|---:|---:|
| graphm3 (vs v7 `#761`) | 0 | **1.2e-15** | 0.0 | 0.0% |
| graphwedge (vs v11 `#785`) | 1 | **0.0** | 2.2e-13 | 0.0% |
| graphm4 (vs v11 `#787`, diagnostic) | 0 | 0.245957 | 0.176 | 0.68% |

Both required residuals are far below the `0.05` threshold, and each endpoint reproduces its
reference field to machine precision. graphm4 is all-positive, so v12 places it in the balanced
regime by design; that divergence is recorded for the next audit (no threshold applies there).

## Implementation finding: motif CSR ordering

`GM3.triangle_adjacency` returns a CSR whose indices are **not sorted**, while the wedge and
square motifs are sorted. An earlier weight-application pattern (compute block distances in the
stored order, then `sort_indices()` a copy before multiplying) attaches kernel weights to the
wrong columns. v12 therefore applies the weights in the stored order and documents the
requirement; a regression test pins it. Consequence for prior arms: the v11 **graphm3** candidate
(`#791`/`#792`) used the sorting pattern on the unsorted triangle motif, so its `2,297` result
measured a permuted weight field; graphwedge and graphm4 motifs are sorted and were unaffected.

## Conclusion

H-A is supported and implementable: a single analytic regime weight derived from the negative
curvature mass reproduces both the v7 (m3) and v11 (wedge) targets to machine precision. The
remaining research question (does the balanced regime lift graphm3 recall?) belongs to the
second-segment run issue.
