## #637 closed: graphm3 selects lambda=0 but does not reproduce #488

- Stage3 `2,315 / 24,772` (`R@10=0.0934523`), gate B `2,468` **FAIL** (-153 vs #488).
- Gate is correct: `rho 0.971700 -> 0.969347`, `g_rank=0`, `lambda=0.0`, `active_axes=euc_only`; the target file is bit-identical to #488 (`sha256 25cc820c...`).
- Despite exact target equality, Stage2 collision `0.076094` and Stage3 recall differ from #488; the λ=0 branch is not end-to-end bit-equivalent. The remaining discrepancy is in the candidate training pipeline, not the gate/target.
- vs #579 `-51`; vs #622 `+58`.
- Stage4 PASS; R2 `r2:genrec/339/`. Evidence `results/research/issue637/`.
