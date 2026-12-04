## #633 closed: DoG band-pass kernel clears gate A; full-SID still limits

- Stage3 `2,546 / 24,772` (`R@10=0.1027773`), gate A `2,481` **PASS** (+65).
- The DoG shell is active (`psi(0)=0`, peak `1+beta`), L3 first-loss `1,386 -> 1,275`; but full-SID first-loss `714 -> 820`, so total is `-64` vs #579 and `-65` vs #604.
- vs #501 `+95`; vs #612 `+35`.
- Stage2 collision `0.035981`; SID gate pass with diagnostic warnings; Stage4 PASS; R2 `r2:genrec/334/`.
- Evidence `results/research/issue633/`.
