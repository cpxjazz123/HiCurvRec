# Issue #644 verdict

`REFUTED (gate A)`: `2,339` hits (`R@10=0.0944211`), 142 below gate A and 112 below #501. Layer-specific curvature is active (`L1 0.0516`, `L2 0.0136`, `L3 0.0362`) and does protect L2 (`7,883` vs #643 `9,401`), but L1 degrades to `12,780`; total remains below the Euclidean baseline. The layer-decay schedule redistributes the damage rather than creating a gain.

- Stage2 collision `0.031748`; Stage3 `2,339`; Stage4 PASS; R2 `r2:genrec/345/`.
- Paired: #501 `-112`, #612 `-172`, #579 `-271`.
