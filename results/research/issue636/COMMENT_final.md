## #636 closed: native-axis gate passes gate A by one hit

- Stage3 `2,482 / 24,772` (`R@10=0.1001938`), gate A `2,481` **PASS** (+1); `+31` vs Euclidean #501.
- Gate is correct: `rho 0.91917 -> 0.95587`, `g_rank=0.45402`, `g_dist=0.40509`, `lambda=1.0`, `active_axes=curv_only`; the target is bit-identical to #579 (no rotation).
- Yet the trained SID differs from archived #579 (`collision 0.0384` vs `0.0366`) and is `-128` hits below it; this is a trainer/export discrepancy, not a target-axis effect.
- Stage2 collision `0.038400`; SID gate pass with warnings; Stage4 PASS; R2 `r2:genrec/338/`.
- Evidence `results/research/issue636/`.
