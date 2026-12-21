# Round 152 verdict

- Status: REFUTED (H152-1); SUPPORTED (H152-2).
- G4 R@10 `0.095592` vs G3 `0.097974` vs G_uniform `0.101122`.
- Residual `alpha=0.5` anchoring did not reduce effective attention deviation: G4 effective P4 weight `0.3626` vs G3 `0.3517` (uniform `0.3333`); scorer norms increased.
- Target validation paired top-10 hits improved over G_uniform (`+0.1617 pp`, p=`0.00137`), but SID L1 hard ER worsened (`0.796989 -> 0.805870`) and L3 collision worsened (`0.048176 -> 0.049889`); test R@10 dropped `-0.5530 pp`.
- Decision: do not adopt G4. Next hypothesis: G5 uniform-initialized joint co-adaptation (unfreeze projections; no residual; same continuous supervision), testing whether frozen projection mismatch explains the G3/T5 loss.
