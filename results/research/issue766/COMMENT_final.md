## #766 — graphrecip v7 misses the gate

Stage3 **2,164 / 24,772**, R@10 **0.0873566930**, R@5 0.0695947037.

| comparison | delta |
|---|---:|
| threshold 2,234.33 | **−70.33** |
| #500 single (2,132) | +32 |
| #734 (2,227) | −63 |
| #729 expert (2,282) | **−118** |

The balanced v7 kernel does not clear reciprocal mixed-sign structure. Stage2 SID `bfa428a9…`, L1 hard ER `18.850589`, L3 collision `0.045757`.

Clean MCP 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20; trace `rank_mismatches=0`; checkpoint SHA `4422d5e2…`. Stage4 **PASS**, R2 **`r2:genrec/397/`**.

Decision: fourth motif not cleared; do not declare the four-motif route complete and do not proceed to graphffl. graphrecip needs a separate structural diagnosis before v8.
