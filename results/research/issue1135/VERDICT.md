
> **DEFECT NOTE (2026-12-13, issue #1137):** the curvature used here is the custom
> `F = 2 - #triangles`; it is **not** standard augmented Forman-Ricci
> (`F = 4 - d_i - d_j + 3T`). The v55/v56 results are evidence only for the
> custom `2-T` curvature and must not be cited as Forman-Ricci evidence.

# Issue #1135 verdict - NEGATIVE

| metric | v56 | v55 | v54 | Phase 1 | Δ vs Phase 1 |
|---|---:|---:|---:|---:|---:|
| full | **1,879** | 1,769 | 2,013 | 2,136 | -257 |
| L1 | **10,143** | 10,342 | 10,605 | 11,604 | -1,461 |
| L2 | **2,872** | 2,890 | 3,286 | 3,732 | -860 |
| L3 | **2,368** | 2,247 | 2,588 | 2,788 | -420 |
| L2\|L1 | 0.2832 | 0.2794 | 0.3099 | 0.3216 | -0.0385 |
| L3\|L2 | 0.8245 | 0.7775 | 0.7876 | 0.7471 | +0.0774 |
| recall@10 | 0.075852 | 0.071411 | 0.081261 | 0.086226 | -0.010374 |

Main rule `full > 2,136` failed; L1 `> 11,604` failed. Dimensionless Forman
improves over v55 but remains below v54 and Phase 1; `L3|L2` worsens.
