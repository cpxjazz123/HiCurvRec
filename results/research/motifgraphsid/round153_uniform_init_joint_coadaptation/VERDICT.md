# Round 153 verdict

- Status: REFUTED (H153-1); SUPPORTED (H153-2).
- G5 R@10 `0.092645` vs G3 `0.097974` vs G4 `0.095592` vs G_uniform `0.101122`.
- Joint projection+attention co-adaptation lowered target relation loss (`0.558290 -> 0.526063`) and raised target valid JSD Pearson (`0.4131 -> 0.4441`) and Stage5 validation top-10 hits (`+3.4285 pp`, p=`1.62e-104`), but fragmented SID coarse codes (L1 distinct `52 -> 83`), worsened L1 hard ER (`0.796989 -> 0.854594`), and dropped test R@10 by `-0.8477 pp`.
- Target top-10 neighbor overlap vs G_uniform fell to `0.326164`; local neighborhood drift is stronger than G4 (`0.820712`).
- Decision: reject G5; pause blind iterative tuning. Across G3/G4/G5, stronger global continuous relation fit monotonically tracks worse SID/T5. Next research should test local/coarse neighborhood-preserving supervision rather than stronger global JSD correlation.
