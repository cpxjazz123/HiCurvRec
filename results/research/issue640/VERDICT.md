# Issue #640 verdict

`REFUTED (gate A)`: after fixing all three math defects, `2,433` hits (`R@10=0.0982157`), 48 below gate A and 18 below Euclidean #501. The fixes work: inverse/round-trip tests pass, collision drops `0.0477 -> 0.0307`, full-SID `1,289 -> 706`, and hits rise `+89` over #638. But final kappa is `+0.00010064`, essentially zero, and the near-zero manifold loss still does not reproduce the Euclidean baseline. The remaining gap is training-pipeline equivalence, not geometry.

- Stage2 collision `0.030740`; Stage3 `2,433`; Stage4 PASS; R2 `r2:genrec/341/`.
- Paired: #501 `-18`, #612 `-78`, #579 `-177`.
