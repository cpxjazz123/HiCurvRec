# Issue #631 verdict

`REFUTED (gate B)`: `2,363` hits (`R@10=0.0953900`), 105 below gate B and 3 below #579. The targeted L3 repair replicates on graphm3 (`1,319 -> 1,183`, `-136`), but full-SID first-loss degrades `845 -> 981` and erases it. The bandwidth decoupling is a valid L3 lever, not a complete gate-B mechanism.

- Stage2 collision `0.077605`; Stage3 `2,363`; Stage4 PASS; R2 `r2:genrec/333/`.
- Paired: #488 `-105`, #579 `-3`, #622 `+106`.
