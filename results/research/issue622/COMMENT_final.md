## #622 closed: SynergyDualKernelRQ on graphm3 — gate fires, recall does not recover

- Stage3 `2,257 / 24,772` (`R@10=0.0911109`), gate B `2,468` **FAIL**.
- vs #488 graphm3: `-211`; vs #579 graphm3 trace: `-109`; L2 first-loss `8,733`.
- The generic decay gate is active on all-positive curvature (`beta_decay=0.190450`, `beta_plus=0.095225`), so the prior `beta_minus=0` diagnosis is necessary but not sufficient. Re-enabling full-dual synergy does not fix graphm3.
- Stage2 collision `0.075993`, SID gate pass; Stage4 PASS; R2 `r2:genrec/324/`.
- Evidence `results/research/issue622/`; unit test asserts graphwedge equivalence and graphm3 activation.
