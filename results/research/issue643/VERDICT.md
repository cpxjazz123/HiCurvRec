# Issue #643 verdict

`REFUTED (gate A)`: `2,324` hits (`R@10=0.0938156`), 157 below gate A and 127 below #501. The motif gate is correct (`lambda=1`, bases capped at 0.25, deltas nearly unchanged), so this is a real full-curvature run, not cold start. But the large product curvature destroys L2 (`9,401`) while L1 improves, and total falls below the Euclidean baseline. Motif curvature magnitude is not a usable quantization metric at the cap.

- Stage2 collision `0.040718`; Stage3 `2,324`; Stage4 PASS; R2 `r2:genrec/343/`.
- Paired: #501 `-127`, #612 `-187`, #579 `-286`.
