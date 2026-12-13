# Issue #1140 diagnosis

## Main result

`full = 1,708`, below the pre-registered `> 2,136` positive gate and below the
historical v54 (`2,013`), v52 (`1,957`) and v53 (`1,725`). The version is
**NEGATIVE**; m3 gate B is not opened because the first gate failed.

## Layer breakdown

| layer | v58 | Phase 1 | delta |
|---|---:|---:|---:|
| L1 | 9,074 | 11,604 | -2,530 |
| L2 | 2,658 | 3,732 | -1,074 |
| L3 | 2,141 | 2,788 | -647 |
| full | 1,708 | 2,136 | -428 |

- First-loss: L1 `15,698`, L2 `22,114`, L3 `22,631`; L1 remains the dominant
  absolute loss (15,698, not below the Phase 1 first-loss).
- `L2|L1 = 0.292925` (Phase 1 `0.3216`, delta `-0.028675`).
- `L3|L2 = 0.805493` (Phase 1 `0.7471`, delta `+0.058393`): relative L3
  transfer improved, but the absolute L3 count still fell by 647.

## Stage2 / SID

- single card, world 1, global batch 4096 (`1024 * 4` accumulation), 1000
  epochs, seed 42.
- SID SHA `e74835f028eb...`; collision `0.0460593`.
- occupancy: L1 `253 / 153`, L2 `256 / 279`, L3 `256 / 108`
  (`unique / max_bucket`).
- SID quality gate: collision `0.0461 < 0.40`; quant error `0.0617`; effective
  rank `5.00`; allowed.
- `stage2_changed = 0`; manifest check exit 0.

## Interpretation

Degree orthogonalization removed the #1137 edge-level degree equivalence
(`rho=0.0513`), but the component-level beta/mean-degree correlation remains
`0.681` and 218/235 components have `beta=0`. This run tests the residual
signal as-is; it does not recover the Phase 1 L1 prefix allocation. The negative
result is therefore evidence against this component-level beta modulation under
the current prefix loss, not evidence about edge-level curvature alone.

No Stage4, R2, replay, multi-seed or tuning was run.
