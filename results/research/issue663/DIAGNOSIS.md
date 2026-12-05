# Issue #663 diagnosis

#647/#648 v2 passed stage one (A 2,578; m3 2,301) and gate B is now 2,237 after #653. This round transplants the same two-scale damped kernel to the 4-ring motif `graphm4` with no mechanism or hyperparameter edits.

## Zero-curvature equivalence
`kernel_adjacency` with `beta_minus=beta_plus=0` returns the square-motif adjacency unchanged. `_build_arrays_baseline` mirrors `graphm4.build_arrays`; the rebuilt `raw/coords/mu/sd/valid/item_ids/content_digest` are bit-identical to the frozen m4 builder.

## Real target
- curvatures `[0.060445, 0.308802, 0.069431, 0.515110]`; `beta_minus=0`, `beta_plus=0.059946`.
- Jaccard Q10/Q50/Q90/mean `0.002271/0.009996/0.109195/0.034977`.
- Kernel min/max/mean `1.01179/1.05848/1.03334`; weight mean `1.03334`.
