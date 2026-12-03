# Issue #595 diagnosis

`#593` repaired all four implementation defects, yet A stayed 73 below `#579` and B 123 below
`#488`; `graphm3` L2 first failure rose to 8,328 and `L2|L1` fell to 0.3357. The 11-round target-only
series consistently capped at effective rank 4.0–4.3 and produced L1/L2/L3 trade-offs.

Competing explanations: (a) flat graph loss leaves codebooks geometrically blind (diagonal
hierarchical path fixes it); (b) the frozen assignment/evaluation is binding, so codebook
alignment cannot move recall; (c) the curvature weights over-regularise and collapse L2.

The new path is tested by the white-box gradient diagonal tests, the actual Stage2 audit losses
and the same dual gates. A/B outcomes decide (a)/(b); no parameter search.

## Six answers
1. Fix the codebook's missing direct geometric gradient.
2. STE algebra and the measured flat-gradient path in `#593`.
3. The prefix bands give each codebook its own ordered spectral target.
4. A read-only forward extension plus a shared frozen head, not a new head or target.
5. Gate hits plus `audit_cb_l1_8/l2_16/l3_32` and L2/L3 first-failure counts.
6. Whether hierarchical codebook alignment helps, is neutral, or competes with the decoder.
