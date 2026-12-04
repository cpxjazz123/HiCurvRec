# Issue #622 verdict

`REFUTED`: the gain-scaled decay gate fires on graphm3 (`beta_decay=0.190450`) but the full dual kernel yields `2,257` hits, below gate B `2,468` and below #579 `2,366`. L2 first-loss `8,733` remains at the level of the single-sphere variant, so the all-positive graphm3 failure is not caused solely by `beta_minus=0`.

- Stage2 collision `0.075993`; Stage3 `R@10=0.091111`.
- Paired vs #488: `-211` hits (`545` lost / `334` gained).
- Paired vs #579 trace: `-109` hits (`470` lost / `361` gained).
- Stage4 PASS, R2 `r2:genrec/324/`.
