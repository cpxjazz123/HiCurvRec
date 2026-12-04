# Issue #635 verdict

`REFUTED (gate A)`: `2,473` hits (`R@10=0.0998305`), 8 below gate A, 137 below #579, but 22 above Euclidean #501. The gate is mathematically active (`lambda=1`) and Procrustes is exact, yet rotating the curvature target into the Euclidean frame removes the L1 advantage that made unaligned #579 strong. The mechanism is a correct implementation of a losing alignment choice.

- Stage2 collision `0.040919`; Stage3 `2,473`; Stage4 PASS; R2 `r2:genrec/336/`.
- Paired: #501 `+22`, #612 `-38`, #579 `-137`, #604 `-138`.
