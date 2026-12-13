# Issue #1131 verdict - NEGATIVE

| metric | v54 | v53 | v52 | Phase 1 | Δ vs Phase 1 |
|---|---:|---:|---:|---:|---:|
| full | **2,013** | 1,725 | 1,957 | 2,136 | -123 |
| L1 | **10,605** | 8,589 | 10,024 | 11,604 | -999 |
| L2 | **3,286** | 2,521 | 2,889 | 3,732 | -446 |
| L3 | **2,588** | 2,159 | 2,464 | 2,788 | -200 |
| L2\|L1 | 0.3099 | 0.2935 | 0.2882 | 0.3216 | -0.0117 |
| L3\|L2 | 0.7876 | 0.8564 | 0.8529 | 0.7471 | +0.0405 |
| recall@10 | 0.081261 | 0.069635 | 0.079001 | 0.086226 | -0.004965 |

Main rule `full > 2,136` failed; L1 `> 11,604` failed. v54 improves over v52
and v53 on every layer and ratio, but remains below Phase 1. The uniform
zero-mode anchor is directionally useful, not sufficient.
