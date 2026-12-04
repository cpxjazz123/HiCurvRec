## #627 closed: BoundedDualKernel v2 on graphm3 — gate B not cleared

- Stage3 `2,370 / 24,772` (`R@10=0.0956725`), gate B `2,468` **FAIL** (-98 vs #488).
- The bounded floor is active (`kernel_hyp_min=0.80968`) but L2 first-loss stays at `8,735` (vs #622 `8,733`), so tail clipping was not the sole cause of graphm3's L2 failure.
- Gains vs #622 `+113` and #579 `+4`; losses vs #488 `-98`. L1 improves to `11,525`, L2/full-SID degrade.
- Stage2 collision `0.072364`; SID gate pass without warnings; Stage4 PASS; R2 `r2:genrec/329/`.
- Evidence `results/research/issue627/`.
