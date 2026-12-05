## #638 closed: learnable kappa is active but fails gate A

- Stage3 `2,344 / 24,772` (`R@10=0.0946230`), gate A `2,481` **FAIL** (-137).
- The mechanism is not a no-op: `theta_kappa=0.005308`, `kappa=+0.002654`, theta gradient non-zero and finite across DDP.
- Learned positive curvature improves L2 (`7,425`) and L3 (`885`), but L1 rises to `12,829` and full-SID to `1,289`; total is `-107` vs #501 and `-266` vs #579.
- Stage2 collision `0.047672`; SID gate pass; Stage4 PASS; R2 `r2:genrec/340/`.
- Evidence `results/research/issue638/`.
