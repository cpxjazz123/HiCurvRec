## #749 — target not met; marginal hypothesis falsified

v4 matched #579's edge marginal almost exactly: Q25/Q50/Q75 `0.4528/0.7426/0.8992` vs #579 `0.4528/0.7426/0.8992`, enhanced `7.2943%` vs `7.2943%`, Spearman `0.999825`, max edge diff `0.04076`. Target-build `zero_diag.py` and `graphcoord.py` are byte-identical to #579.

Stage3 clean MCP (per-rank 1024/global 4096): **2,474 / 24,772**, R@10 `0.0998708219`.

| comparison | delta |
|---|---:|
| v3 #748 (2,466) | **+8** |
| K_geo v1 #741 (2,478) | −4 |
| baseline #501 (2,451) | +23 |
| #579 (2,610) | **−136** |

So the 144-hit v3 gap is **not** explained by marginal amplitude or target-build code. The remaining cause is target geometry: v4 vs #579 target coordinates differ by mean `0.309` (sign-aligned `0.281`), pairwise-distance correlation `0.99518`, despite near-identical edge weights.

Archive chain is green: trace `rank_mismatches=0`; Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/390/`**.

Decision: do not migrate v4. v5 should audit deterministic SVD sign/rotation and target-geometry sensitivity, using #579 target geometry as an upper-bound diagnostic — not another marginal calibration.
