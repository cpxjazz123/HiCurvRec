# Issue #329 — VERDICT

## Setup

Read-only. The 2018 training graph (undirected co-occurrence, two temporal halves: window1/window2
rows of the train split); the paper-style triangle curvature estimate
`K = (d_vu² + d_vw² − d_uw²) / (2 d_vu d_vw)` on 200k sampled (v; u,w) triples per window (BFS hop
distances ≤3, all reached); the degree-preserving randomisation control (200k double-edge swaps);
the candidate geometries (Euclidean 0, hyperbolic −c, hyperbolic×spherical mixture); the scale fit
on window1 and applied frozen on window2. No training/decoding changes.

## Results

| window | edges | triples | positive share | negative share | mean | quantiles |
|---|---|---|---|---|---|---|
| window1 | 60,526 | 200,000 | 3.97 % | 96.03 % | −0.940 | all −1.0 |
| window2 | 58,554 | 200,000 | 4.86 % | 95.14 % | −0.927 | all −1.0 |
| control (deg-pres.) | — | 200,000 | **7.30 %** | 92.70 % | −0.890 | — |

* **The hop-distance estimator is discrete-saturated**: with integer hops the estimate collapses
  to {−1, +0.5}, so every quantile except the positive tail is exactly −1; the distribution is not
  a smooth curvature and cannot by itself identify a product geometry.
* **The observed positive-curvature share is below the degree-preserving null** (3.97–4.86 % vs
  7.30 %): the real graph's triangle rate is lower than chance — the graph is *more* negatively
  curved than the randomised control, not more positively curved.
* The window1→window2 drift (3.97 % → 4.86 %) is within the same order, but the control's positive
  share (7.3 %) exceeds both, so the "stable product geometry" claim is not supported.
* The candidate comparison as computed is partly circular (the H×S mixture's positive share is set
  by the observed share); the Euclidean/hyperbolic candidates (0 / all-negative) fit the saturated
  estimator trivially. No candidate is selected.
* The existing BFS estimator (#291 weights) is a smoothed edge-level proxy, a different quantity
  from the paper's triangle curvature; the two are not directly comparable.

## Conclusion

On this estimator the 2018 training graph does not provide evidence for a stable product geometry:
the discrete hop curvature saturates, the positive share is below the degree-preserving null, and
the candidate comparison is not independent. Per the acceptance ("if the match is not stable and
does not beat the randomisation control, report honestly and do not train a mechanism"), **no
mechanism training follows from this audit**. A proper test would need the paper's weighted
distance scale (the graph's original distances or the embedding-induced metrics), which the
existing assets do not provide in a form comparable across windows.

## Limits

Discrete hop distances; sampled triples; one dataset; the paper's exact §3.2 normalisation was not
reproduced; the candidate comparison is illustrative, not evidential.

Artifacts: `ANALYSIS_329.json`, `analysis_329.py`.
