
> **DEFECT NOTE (2026-12-13, issue #1137):** the curvature used here is the custom
> `F = 2 - #triangles`; it is **not** standard augmented Forman-Ricci
> (`F = 4 - d_i - d_j + 3T`). The v55/v56 results are evidence only for the
> custom `2-T` curvature and must not be cited as Forman-Ricci evidence.

# Issue #1133 verdict - NEGATIVE

| metric | v55 | v54 | v52 | Phase 1 | Δ vs Phase 1 |
|---|---:|---:|---:|---:|---:|
| full | **1,769** | 2,013 | 1,957 | 2,136 | -367 |
| L1 | **10,342** | 10,605 | 10,024 | 11,604 | -1,262 |
| L2 | **2,890** | 3,286 | 2,889 | 3,732 | -842 |
| L3 | **2,247** | 2,588 | 2,464 | 2,788 | -541 |
| L2\|L1 | 0.2794 | 0.3099 | 0.2882 | 0.3216 | -0.0422 |
| L3\|L2 | 0.7775 | 0.7876 | 0.8529 | 0.7471 | +0.0304 |
| recall@10 | 0.071411 | 0.081261 | 0.079001 | 0.086226 | -0.014815 |

Main rule `full > 2,136` failed; L1 `> 11,604` failed. Forman activation improves
over v53 but loses to v54 and v52 on full/L1; the very small `t=0.02749` leaves
the target close to Phase 1 and does not translate into ranking gain.
