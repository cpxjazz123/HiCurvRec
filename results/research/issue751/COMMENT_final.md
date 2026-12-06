## #751 — SVD diagnosis; v5 is the first viable K_geo

Diagnostics: #579 and v4 use the same Stage3 layout (1024/rank, 4 ranks, global 4096). The top-32 diffusion SVD has a relative gap of **0.00909**, principal cosine min **0.8137** (median 0.9955), so tiny kernel differences rotate the subspace. v4's target pair-distance correlation to #579 is 0.99518.

v5 stabilizes the target SVD by grouping near-degenerate singular values, canonicalising each group with a fixed projection, and only then truncating to 32. Stage3 clean MCP (1024/rank):

**2,541 / 24,772**, R@10 **0.1025754885**, R@5 0.0818262554.

| comparison | delta |
|---|---:|
| K_geo v1 #741 (2,478) | **+63** |
| v4 #749 (2,474) | **+67** |
| v3 #748 (2,466) | +75 |
| R2 163 (2,550) | **−9** |
| #579 (2,610) | **−69** |
| #604 (2,611) | −70 |

First loss L1 12,070 / L2 7,967 / L3 1,332 / full 862; trace `rank_mismatches=0`; Stage4 **PASS**, R2 **`r2:genrec/391/`**.

Decision: v5 is the current universal K_geo best and is close enough for a controlled `graphm4` migration, but it is not equivalent to #579 and does not meet the 2,610 target. Do not run another wedge marginal tuning loop; migrate the v5 target builder instead.
