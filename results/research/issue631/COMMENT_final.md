## #631 closed: RoleScale on graphm3 repairs L3 but does not clear gate B

- Stage3 `2,363 / 24,772` (`R@10=0.0953900`), gate B `2,468` **FAIL** (-105 vs #488).
- The sharp sphere kernel again works on its target: L3 first-loss `1,319 -> 1,183` (-136 vs #579). But full-SID first-loss rises `845 -> 981`, so total is `-3` vs #579 and `+106` vs #622.
- Stage2 collision `0.077605`; SID gate pass without warnings; Stage4 PASS; R2 `r2:genrec/333/`.
- Evidence `results/research/issue631/`.
