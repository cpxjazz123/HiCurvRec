# Issue #629 verdict

`PASS (gate A, partial mechanism)`: with the sphere kernel sharpened to `(Q10,Q25)`, `RoleScaleDualKernelRQ` reaches `2,509` hits (`R@10=0.1012837`), clearing gate A by 28. The L3 hypothesis is supported: L3 first-loss falls `1,386 -> 1,264` relative to #579. The gain is offset by full-SID first-loss rising `714 -> 827`, so total hits remain `-101` vs #579 and `-2` vs #612. The decoupling works on its target layer but does not improve overall quality.

- Stage2 collision `0.040012`; Stage3 `2,509`; Stage4 PASS; R2 `r2:genrec/331/`.
- Paired: #501 `+58`, #612 `-2`, #579 `-101`, #604 `-102`.
