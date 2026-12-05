# Issue #642 diagnosis (ProductCurvQuantRQ, graphwedge)

## Result
- Curvatures stay near zero: `c_minus=0.00062396`, `c_plus=0.00054171`; `alpha_minus=0.050000`, `alpha_plus=0.046583`.
- Stage2 `final_collision=0.031244`; Stage3 `2,470 / 24,772`, `R@10=0.0997093`; gate A `2,481` **FAIL** by 11.
- vs #501 `+19`; vs #612 `-41`; vs #579 `-140`.
- L1 first-loss `12,278`, L2 `8,308`, L3 `975`, full-SID `741`.

## Interpretation
The product-manifold quantization path is active (nonzero learned `c_minus/c_plus`, geodesic selection used in every layer), and it improves over the Euclidean baseline by `+19` with a low collision `0.0312`. It still misses gate A by 11. The learned curvatures are tiny (`~6e-4`), so the product geometry is close to Euclidean; the result is a marginal gain, not a gate-A pass. The mechanism is correctly wired but does not move far enough from the Euclidean fixed point.
