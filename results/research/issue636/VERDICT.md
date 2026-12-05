# Issue #636 verdict

`PASS (gate A, marginal)`: `2,482` hits (`R@10=0.1001938`), one above gate A, 31 above Euclidean #501. The gate and no-rotation target are correct (`lambda=1`, `curv_only`, target hash identical #579), but the trained SID differs from archived #579 (`collision 0.0384` vs `0.0366`) and lands 128 hits below it. The dual-axis mechanism is a correct gate/readout implementation; its current wiring does not reproduce #579 results, which is the next discrepancy to audit.

- Stage2 collision `0.038400`; Stage3 `2,482`; Stage4 PASS; R2 `r2:genrec/338/`.
- Paired: #501 `+31`, #612 `-29`, #579 `-128`, #604 `-129`.
