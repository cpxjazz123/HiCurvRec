## #634 closed: DoG on graphm3 — L3 improves, gate B fails badly

- Stage3 `2,249 / 24,772` (`R@10=0.0907880`), gate B `2,468` **FAIL** (-219 vs #488).
- DoG again lowers L3 first-loss (`1,319 -> 923`), but L1 rises to `12,483` and L2 to `8,286`; total is `-117` vs #579 and `-8` vs #622.
- The anti-collapse shell removes too much near-neighbor attraction on all-positive curvature; the L3 gain does not survive to total recall.
- Stage2 collision `0.076396`; SID gate pass without warnings; Stage4 PASS; R2 `r2:genrec/335/`.
- Evidence `results/research/issue634/`.
