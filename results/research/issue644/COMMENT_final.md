## #644 closed: layer-wise product curvature still misses gate A

- Stage3 `2,339 / 24,772` (`R@10=0.0944211`), gate A `2,481` **FAIL** (-142).
- Per-layer gates learn distinct curvatures (`L1 0.0516`, `L2 0.0136`, `L3 0.0362`; `lambda=1`).
- L2 is protected relative to #643 (`7,883` vs `9,401`), but L1 falls to `12,780`; total is `-112` vs #501 and `-271` vs #579.
- Layer decay redistributes the curvature damage rather than producing a net gain.
- Stage4 PASS; R2 `r2:genrec/345/`. Evidence `results/research/issue644/`.
