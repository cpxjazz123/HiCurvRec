## #756 — graphm3 v5 misses the threshold by 6 hits

Stage3 **2,296 / 24,772**, R@10 **0.0926852898**, R@5 0.0747618279.

| comparison | delta |
|---|---:|
| threshold 2,301.33 | **−5.33** |
| #488 single baseline 2,468 | **−172** |
| graphm3 expert #579 2,366 | **−70** |
| base_rq 2,093 | +203 |

Clean MCP 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20; trace `rank_mismatches=0`; checkpoint SHA `9d7cd72e…`. Stage2 SID `2c3c0d97…`, L1 hard ER `15.530248`, L3 collision `0.079016`. Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/394/`**.

Decision: graphm3 gate not cleared; do not start graphrecip. The universal v5 construction needs a graphm3-specific target-geometry diagnosis before further transfer, not another threshold retry.
