# Issue #642 verdict

`REFUTED (gate A)`: `2,470` hits (`R@10=0.0997093`), 11 below gate A, but `+19` above Euclidean #501. The product-manifold selection and learnable H×S curvatures are active (`c_minus=6.24e-4`, `c_plus=5.42e-4`) and collision is low (`0.0312`), yet the geometry stays near Euclidean and the gain is too small for gate A. This is a correct implementation of a marginal mechanism, not a gate-A mechanism.

- Stage2 collision `0.031244`; Stage3 `2,470`; Stage4 PASS; R2 `r2:genrec/342/`.
- Paired: #501 `+19`, #612 `-41`, #579 `-140`.
