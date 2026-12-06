## #768 — graphrecip v8 still misses; edge-sign hypothesis disproved

Stage3 **2,163 / 24,772**, R@10 **0.0873163249**, R@5 0.0710075892.

v8 raised edge correlation with #729 from Pearson `−0.603` to **0.949** (sign agreement 29.6% → 89.4%), but retrieval is **−1** vs v7 (2,164) and still **−71.33** below the 2,234.33 threshold. The edge-order sign is not the cause of the 2,164–2,282 gap.

| comparison | delta |
|---|---:|
| threshold 2,234.33 | **−71.33** |
| v7 (2,164) | −1 |
| #734 (2,227) | −64 |
| #729 (2,282) | **−119** |

Stage2 SID `4e4e32f5…`, L1 hard ER `17.984622`, L3 collision `0.044951`. Clean MCP 4×DDP, per-rank 1024, global 4096; trace `rank_mismatches=0`; checkpoint SHA `b426ae49…`. Stage4 **PASS**, R2 **`r2:genrec/399/`**.

Decision: four-motif completion still blocked; do not start graphffl. Next graphrecip work must target target geometry/amplitude, not another edge-order variant.
