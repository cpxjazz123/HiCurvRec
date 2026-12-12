# Issue #1126 diagnosis - v51b layered loss

## Prior negative result (#1125)

| metric | Phase 1 | v51b | delta |
|---|---:|---:|---:|
| full | 2,136 | 1,776 | -360 |
| L1 | 11,604 | 9,716 | -1,888 |
| L2 | 3,732 | 2,814 | -918 |
| L3 | 2,788 | 2,255 | -533 |
| L2|L1 | 0.3216 | 0.2896 | -0.0320 |
| L3|L2 | 0.7471 | 0.8014 | +0.0543 |

L1 remains the largest absolute loss; L1→L2 conditional transfer is worse.
The v51b implementation and protocol were valid; this is a scientific negative.

## v52 targeted hypothesis

Use the same curvature gate at three granularities:

- L1 target `G²Z` (coarser);
- L2 target `GZ` (v51b);
- L3 target `Z` (Phase 1);

with L1/L2 losses only on beta>0 rows and L3 on all valid rows. This should
give the first codebook a coarser structure and improve L1 / `L2|L1`.

## Boundary

First-stage only. No Stage2/SID/Stage3/Stage4/R2/training.
