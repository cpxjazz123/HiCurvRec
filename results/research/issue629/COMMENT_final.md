## #629 closed: RoleScaleDualKernelRQ clears gate A; L3 repaired but full-SID pays

- Stage3 `2,509 / 24,772` (`R@10=0.1012837`), gate A `2,481` **PASS** (+28).
- L3 first-loss drops `1,386 -> 1,264` (the sharp `(Q10,Q25)` sphere kernel works on its target layer), but full-SID first-loss rises `714 -> 827`; total is `-101` vs #579 and `-2` vs #612.
- Stage2 collision `0.040012`; SID gate pass with diagnostic warnings; Stage4 PASS; R2 `r2:genrec/331/`.
- Implementation note: `kernel_adjacency` defaulted to `_sigmas` and silently ignored the sharp bandwidth; fixed to `_positive_sigmas` with a regression test before training.
- Evidence `results/research/issue629/`.
