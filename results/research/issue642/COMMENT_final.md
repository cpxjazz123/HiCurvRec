## #642 closed: product-manifold quantization misses gate A by 11

- Stage3 `2,470 / 24,772` (`R@10=0.0997093`), gate A `2,481` **FAIL** (-11); `+19` vs Euclidean #501.
- Product geometry is active: `c_minus=0.00062396`, `c_plus=0.00054171`, geodesic selection in every quantizer; collision `0.031244`.
- But curvatures stay tiny and the gain is marginal; `-41` vs #612 and `-140` vs #579.
- Stage2 collision `0.031244`; SID gate pass; Stage4 PASS; R2 `r2:genrec/342/`.
- Evidence `results/research/issue642/`.
