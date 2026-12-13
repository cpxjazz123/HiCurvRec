# Issue #1152 report - v60e wiring and identity repair

**Status: PASS (mechanism implementation repair; no training).**

## Repairs

- `train_rqvae.py` now calls `W.collapse_gate` every epoch, records
  `collapse_ratio`, and raises `COLLAPSE` if
  `mean||r|| < 0.7 * mean||r0||`.
- Direction gate is `abs(cos) < 0.9`; `direction_precheck.py` and the trainer
  use `W.direction_cosine`.
- External frozen target identity is unified:
  `f1ea4cc23722bf84527018d2bca8c541b02baa979e03d41b1ccead86f3bcb57d`.
- Tautological test replaced by real negative tests.

## Measurements

| item | value |
|---|---:|
| `cos` / `abs(cos)` | -0.518897 / **0.518897** (<0.9) |
| non-absorbable first 4,096 | 0.985398 |
| non-absorbable first 1,024 valid | 0.978257 |
| `P0Delta` float64 | **4.04e-20** |
| `P0Delta` float32 boundary | **1.34e-10** |
| collapse threshold | **0.096239** |
| frozen target SHA | `f1ea4cc2...` |
| tests | **15 passed** |

No Stage2/SID/Stage3/Stage4/R2 training, no Stage3 rerank, no tuning.
