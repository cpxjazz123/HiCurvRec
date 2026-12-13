# Issue #1151 report - v60d external frozen Delta

**Status: PASS (mechanism/evidence repair; no training).**

## Frozen target

| item | value |
|---|---:|
| target SHA-256 | `e5b56f13...` |
| valid nodes | 2,052 |
| `mean||r0||` | 0.132729 |
| `Delta` max | 0.831233 |
| target `requires_grad` | false |
| P0 float64 | 9.18e-19 |

The target is built once from the frozen Phase-1 encoder and loaded by the
trainer; the training loop no longer calls `delta_target` on live residuals.

## Direction / collapse

| gate | value |
|---|---:|
| `cos(grad_r L_aux, -r)` | **-0.717233** (<0.9 PASS) |
| non-absorbable first 4,096 | 0.935740 |
| non-absorbable first 1,024 valid | 0.903233 |
| collapse threshold `0.7*mean||r0||` | 0.096239 |
| collapse ratio | 0.7 |

## Tests

- `pytest tests -q`: **14 passed**
- host-local tests use `pytestmark = skipif` when the frozen graph asset is
  absent.
- two optimizer steps leave frozen `Delta`, L1 tokens and L1 codebook bitwise
  unchanged.
- `model/*.py` 4/4 euclidean reference.

No Stage2/SID/Stage3/Stage4/R2 training, no Stage3 rerank, no tuning.
