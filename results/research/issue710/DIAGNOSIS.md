# Issue #710 diagnosis

## Observation

recip coverage is only 20.68% and the frozen baseline is 2,132; the gate is
2,162. m3 and ffl are exempt after negative results. recip's sparse, pair-like
structure may favour negative curvature.

## Competing explanations

- H1: a learnable signed curvature with a geodesic Huber improves recip beyond
  2,162 by matching its sparse geometry.
- H0: recip does not prefer a non-Euclidean curvature; the frozen baseline
  remains best.

## Evidence

- The reciprocal target has only ~2k valid items, so the graph term is sparse.
- Geodesic distance reduces to Euclidean at c=0; the Euclidean branch must be
  bitwise identical to the frozen loss.
- A straight-through first-order curvature derivative at c=0 is required because
  the exact geodesic distance has no linear term in c.

## Six pre-training questions

1. Problem: recip experts have not passed the 2,162 gate.
2. Evidence: sparse reciprocal pairs may have tree-like geometry.
3. Mechanism: curvature changes the distance and therefore the Huber gradient.
4. Difference: signed learnable curvature, no hand-set geometry.
5. Metric: Stage3 hits > 2,162 with c != 0 and the corresponding branch called.
6. If negative: recip may remain Euclidean, recorded as such.
