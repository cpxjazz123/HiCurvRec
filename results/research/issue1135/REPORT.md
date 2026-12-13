# Issue #1135 report - v56 normalized Forman pilot

> **DEFECT NOTE (2026-12-13, issue #1137):** the curvature used here is the custom
> `F = 2 - #triangles`; it is **not** standard augmented Forman-Ricci
> (`F = 4 - d_i - d_j + 3T`). The v55/v56 results are evidence only for the
> custom `2-T` curvature and must not be cited as Forman-Ricci evidence.

## Result

**NEGATIVE.** One authorized single-card run; no Stage4/R2/replay/multi-seed.

| metric | v56 | v55 | v54 | Phase 1 |
|---|---:|---:|---:|---:|
| full | 1,879 | 1,769 | 2,013 | 2,136 |
| L1 | 10,143 | 10,342 | 10,605 | 11,604 |
| L2 | 2,872 | 2,890 | 3,286 | 3,732 |
| L3 | 2,368 | 2,247 | 2,588 | 2,788 |
| L2\|L1 | 0.2832 | 0.2794 | 0.3099 | 0.3216 |
| L3\|L2 | 0.8245 | 0.7775 | 0.7876 | 0.7471 |
| recall@10 | 0.075852 | 0.071411 | 0.081261 | 0.086226 |

First losses: L1 `14,629`, L2 `21,900`, L3 `22,404`.
`stage3_count_only=true`, `n_eval=24,772`.

## Stage2

- run `stage2_2914666183d14d66820c813b51af9163`; exit 0; 1000 epochs; single card.
- SID SHA `3584c9dd...`; collision `0.0457569`.
- occupancy: L1 `253/145`, L2 `256/256`, L3 `256/98`.
- binding `766341c7...`; layer record `d07a0624...`.
- Stage2 unchanged after Stage3: manifest diff exit 0, zero lines.
