# Issue #637 verdict

`REFUTED (gate B)`: `2,315` hits (`R@10=0.0934523`), 153 below gate B and 51 below #579. The gate correctly selects `lambda=0` and the target file is bit-identical to #488, but the trained SID (`collision 0.0761`) does not reproduce #488. Strict target equality is necessary but not sufficient; the remaining gap is in the training pipeline, and must be audited before the λ=0 branch can be called a strict Euclidean equivalence.

- Stage2 collision `0.076094`; Stage3 `2,315`; Stage4 PASS; R2 `r2:genrec/339/`.
- Paired: #488 `-153`, #579 `-51`, #622 `+58`.
