## #643 closed: motif-driven product curvature fails gate A

- Stage3 `2,324 / 24,772` (`R@10=0.0938156`), gate A `2,481` **FAIL** (-157).
- Gate is correct: `lambda=1.0`, `c0_minus=c0_plus=0.25`; final `c_minus=c_plus=0.25`, deltas nearly zero.
- Full product curvature improves L1 (`11,614`) and L3 (`756`), but L2 collapses to `9,401` (vs #501 `8,104`), so total is `-127` vs #501 and `-286` vs #579.
- Motif curvature magnitude at the cap is not a usable quantization metric; the cold-start fix exposes a worse geometry.
- Stage4 PASS; R2 `r2:genrec/343/`. Evidence `results/research/issue643/`.
