# Issue #634 verdict

`REFUTED (gate B)`: `2,249` hits (`R@10=0.0907880`), 219 below gate B and 117 below #579. The DoG shell again improves L3 (`1,319 -> 923`), but on graphm3 it also damages L1 (`12,483`) and L2 (`8,286`), so total collapses to near #622 (`-8`). Band-pass sphere reshaping does not transfer to all-positive curvature as a gate-B mechanism.

- Stage2 collision `0.076396`; Stage3 `2,249`; Stage4 PASS; R2 `r2:genrec/335/`.
- Paired: #488 `-219`, #579 `-117`, #622 `-8`.
