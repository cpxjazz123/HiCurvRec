# Issue #633 verdict

`PASS (gate A)`: DoG reaches `2,546` hits (`R@10=0.1027773`), clearing gate A by 65. The band-pass kernel is active by construction, yet full-SID first-loss remains `820` (vs #579 `714`), so total is `-64` vs #579 and `-65` vs #604. L3 improves `1,386 -> 1,275`, confirming the shell targets L3, but the anti-collapse design does not restore fourth-code survival.

- Stage2 collision `0.035981`; Stage3 `2,546`; Stage4 PASS; R2 `r2:genrec/334/`.
- Paired: #501 `+95`, #612 `+35`, #579 `-64`, #604 `-65`.
