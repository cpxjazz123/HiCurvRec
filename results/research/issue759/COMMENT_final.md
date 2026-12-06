## #759 — graphm3 v6 still misses the threshold

Stage3 **2,273 / 24,772**, R@10 **0.0917568222**, R@5 0.0731874697.

| comparison | delta |
|---|---:|
| threshold 2,301.33 | **−28.33** |
| v5 #756 (2,296) | **−23** |
| #488 single baseline (2,468) | **−195** |
| graphm3 expert #579 (2,366) | **−93** |

The continuous, sign-independent v6 kernel (52.4% damped, 47.6% enhanced) is mathematically correct but retrieval is worse than v5. Stage2 L3 collision `0.074078` (v5 `0.079016`); SID `bb4a4768…`, L1 hard ER `13.493225`.

Clean MCP 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20; trace `rank_mismatches=0`; checkpoint SHA `83669ebb…`. Stage4 **PASS**, R2 **`r2:genrec/395/`**.

Decision: do not start graphrecip; graphm3 needs a structural target fix, not another decay-curve variant on the same split.
