# Issue #646 verdict

`REFUTED (gate A)`: `2,460` hits (`R@10=0.0993057`), 21 below gate A and only `+9` above Euclidean #501. Jaccard damping is implemented and behaves as expected (`mean phi=0.0175`, tree-like graphwedge), but the damped single-scale sphere kernel loses 150 hits versus the #579 two-scale kernel. Overlap damping is not the missing lever for graphwedge.

- Stage2 collision `0.035779`; Stage3 `2,460`; Stage4 PASS; R2 `r2:genrec/346/`.
- Paired: #501 `+9`, #612 `-51`, #579 `-150`.
