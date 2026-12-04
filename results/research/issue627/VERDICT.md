# Issue #627 verdict

`REFUTED`: the zero-defect bounded kernel yields `2,370` hits (`R@10=0.0956725`), below gate B `2,468` by 98. The bounded floor (`kernel_hyp_min=0.80968`) does not repair graphm3's L2 first-loss (`8,735` vs #622 `8,733`), so the failure is not only the unbounded exponential's tail clipping. The kernel does improve graphm3 over #622 by `+113` and matches #579 (`+4`), but it remains below Euclidean #488.

- Stage2 collision `0.072364`; Stage3 `2,370`; Stage4 PASS; R2 `r2:genrec/329/`.
- Paired: #488 `-98`, #579 `+4`, #622 `+113`; L1 `11,525`, L2 `8,735`, L3 `1,289`, full SID `853`.
