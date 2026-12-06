## #763 — graphm3 v7 clears the gate and beats the expert

Stage3 **2,377 / 24,772**, R@10 **0.0959551106**, R@5 0.0776683352.

| comparison | delta |
|---|---:|
| threshold 2,301.33 | **+75.67** |
| v5 #756 (2,296) | **+81** |
| v6 #759 (2,273) | **+104** |
| graphm3 expert #579 (2,366) | **+11** |
| #488 single baseline (2,468) | −91 |

Balanced continuous kernel `K=exp(g·z/(1+|z|))` resolved the 9× over-decay: kernel `0.855169–1.123861`, mean `0.990809`, enhanced `47.6058%` / damped `52.3942%`. Stage2 SID `f70e563c…`, L1 hard ER `13.042086`, L3 collision `0.078008`.

Clean MCP 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20; trace `rank_mismatches=0`; checkpoint SHA `7286b8c5…`. Stage4 **PASS**, R2 **`r2:genrec/396/`**.

Decision: graphm3 cleard; proceed to the graphrecip v7 first-stage implementation issue (no training).
