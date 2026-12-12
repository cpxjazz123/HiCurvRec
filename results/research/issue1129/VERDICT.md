# Issue #1129 verdict - NEGATIVE

| metric | v53 | v52 | Phase 1 | Δ vs Phase 1 | Δ vs v52 |
|---|---:|---:|---:|---:|---:|
| full | **1,725** | 1,957 | 2,136 | -411 | -232 |
| L1 | **8,589** | 10,024 | 11,604 | -3,015 | -1,435 |
| L2 | **2,521** | 2,889 | 3,732 | -1,211 | -368 |
| L3 | **2,159** | 2,464 | 2,788 | -629 | -305 |
| L2\|L1 | 0.2935 | 0.2882 | 0.3216 | -0.0281 | +0.0053 |
| L3\|L2 | 0.8564 | 0.8529 | 0.7471 | +0.1093 | +0.0035 |
| recall@10 | 0.069635 | 0.079001 | 0.086226 | -0.016591 | -0.009365 |

Main rule `full > 2,136` failed. L1 expectation `> 11,604` failed. v53 is worse
than v52 on every layer and every ratio. The L2=Z reset did not recover L2 or L3;
the L1=G^2 target itself lost 3,015 L1 hits.
