## #754 — graphm4 v5 clears the gate

Stage3 **2,368 / 24,772**, R@10 **0.0955917972**, R@5 0.0766994994.

| comparison | delta |
|---|---:|
| graphm4 baseline #495 (2,306) | **+62** |
| #740 old route (2,364) | +4 |
| graphm4 expert #663 (2,404) | −36 |
| R2 163 (2,550) | −182 |

Clean MCP 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20; trace `rank_mismatches=0`; checkpoint SHA `4a86f1d6…`. Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/392/`**.

Stage2 SID `3779f857…`, L1 hard ER `13.163317`, L3 collision `0.036283`; SID gate `allow=true`.

Decision: graphm4 gate cleared; proceed to the `graphm3` first-stage implementation issue (no training). No further graphm4 tuning on this test split.
