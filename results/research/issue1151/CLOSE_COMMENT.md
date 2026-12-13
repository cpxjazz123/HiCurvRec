## Issue #1151 completed - v60d external frozen Delta (no training)

| item | result |
|---|---:|
| frozen target SHA | `e5b56f13...` |
| `Delta.requires_grad` | false |
| direction cos `grad_r L_aux` vs `-r` | **-0.717233** (<0.9 PASS) |
| non-absorbable first 4,096 | 0.935740 |
| non-absorbable first 1,024 valid | 0.903233 |
| P0 float64 | **9.18e-19** |
| L1 SID mismatches | **0 / 9,922** |
| collapse threshold | **0.096239** (`0.7*mean||r0||`) |
| model files | 4/4 euclidean reference |
| tests | **14 passed** |

The trainer now loads one external frozen `Delta` built from the frozen Phase-1
residual; it no longer constructs the target from live `r`. The target is
`.requires_grad == False` and bitwise unchanged across two optimizer steps; L1
tokens/codebook also remain unchanged. Host-local tests carry `skipif` for a
clean checkout. No Stage2/SID/Stage3/Stage4/R2 training, rerank, or tuning was
run. Future recall remains UNTESTED.
