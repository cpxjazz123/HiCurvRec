## Issue #1152 completed - v60e wiring/identity repair (no training)

| item | result |
|---|---:|
| collapse monitor | called every epoch; `collapse_ratio` logged; `COLLAPSE` on `<0.7*mean||r0||` |
| negative collapse test | `0.5*r0` -> `pass=False` |
| direction gate | `abs(cos)` **0.518897 < 0.9**; ±0.95 rejected |
| non-absorbable first 4,096 | 0.985398 |
| non-absorbable first 1,024 valid | 0.978257 |
| P0 float64 | **4.04e-20** |
| P0 float32 boundary | 1.34e-10 |
| frozen target SHA | `f1ea4cc2...` |
| tests | **15 passed** |

The trainer now calls `collapse_gate` each epoch, uses `abs(cos)<0.9`, and all
module/target identities are unified. Host-local tests are skipped on a clean
checkout. No Stage2/SID/Stage3/Stage4/R2 training, rerank, or tuning was run.
