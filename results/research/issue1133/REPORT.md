# Issue #1133 report - v55 Forman-heat pilot

> **DEFECT NOTE (2026-12-13, issue #1137):** the curvature used here is the custom
> `F = 2 - #triangles`; it is **not** standard augmented Forman-Ricci
> (`F = 4 - d_i - d_j + 3T`). The v55/v56 results are evidence only for the
> custom `2-T` curvature and must not be cited as Forman-Ricci evidence.

## Result

**NEGATIVE.** One authorized single-card run; no Stage4/R2/replay/multi-seed.

| metric | v55 | v54 | v52 | Phase 1 |
|---|---:|---:|---:|---:|
| full | 1,769 | 2,013 | 1,957 | 2,136 |
| L1 | 10,342 | 10,605 | 10,024 | 11,604 |
| L2 | 2,890 | 3,286 | 2,889 | 3,732 |
| L3 | 2,247 | 2,588 | 2,464 | 2,788 |
| L2\|L1 | 0.2794 | 0.3099 | 0.2882 | 0.3216 |
| L3\|L2 | 0.7775 | 0.7876 | 0.8529 | 0.7471 |
| recall@10 | 0.071411 | 0.081261 | 0.079001 | 0.086226 |

First losses: L1 `14,430`, L2 `21,882`, L3 `22,525`.
`stage3_count_only=true`, `n_eval=24,772`.

## Stage2

- run `stage2_3a6b16afa9c140c2805b9d5cf5195202`; exit 0; 1000 epochs; single card.
- SID SHA `96d0228f...`; collision `0.0422294`.
- occupancy: L1 `253/193`, L2 `255/245`, L3 `256/105`.
- binding `1abdff8f...`; layer record `ba60e083...`.
- Stage2 unchanged after Stage3: manifest diff exit 0, zero lines.

## Interpretation

Forman `F=2-#triangles` activates all 235 components, but the global mean
`|F|=3.594` makes `t=0.02749`, much smaller than v54's `0.7097`; the target is
close to Phase 1. v55 improves over v53 but loses to v54 and v52 on full/L1,
and `L2|L1` falls to 0.2794. The pre-registered scale note applies: no tuning
was done. A dimensionless Forman normalization is the next mechanism candidate,
not a rerun of v55.

## Boundaries

No tuning, no repeat seed, no Stage4/R2/replay. `full-SID first-loss` and
per-layer zero-hit proportions are unavailable under COUNT_ONLY.
