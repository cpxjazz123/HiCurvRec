## #772 — graphrecip v9 clears the gate

Stage3 **2,266 / 24,772**, R@10 **0.0914742450**, R@5 0.0727434200.

| comparison | delta |
|---|---:|
| threshold 2,234.33 | **+31.67** |
| v7 #766 (2,164) | +102 |
| v8 #768 (2,163) | +103 |
| #734 (2,227) | +39 |
| #729 expert (2,282) | **−16** |

The tanh amplitude restored the #729 dynamic range (q75 1.384 vs 1.420; max 1.597 vs 1.639). Stage2 SID `f1b7fd84…`, L1 hard ER `19.013008`, L3 collision `0.046160`.

Clean MCP 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20; trace `rank_mismatches=0`; checkpoint SHA `154b193f…`. Stage4 **PASS**, R2 **`r2:genrec/400/`**.

Decision: graphrecip gate cleared; four-motif K_geo route complete at issue thresholds. Prepare graphffl directed extension; no further recip retuning.
