# Issue #1090 report - m4-v2 residual pilot

## Result: NEGATIVE, stop m4

| metric | m4 Phase 1 | m4-v1 | m4-v2 | Δ vs Phase 1 | Δ vs v1 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,021 | 1,970 | **1,957** | **-64** | **-13** |
| R@10 | 0.0815840 | 0.0795253 | 0.0790005 | -0.0025836 | -0.0005248 |
| L1 survived | 10,360 | 11,667 | 10,620 | +260 | -1,047 |
| L2 survived | 3,345 | 3,615 | 3,345 | 0 | -270 |
| L3 survived | 2,527 | 2,473 | 2,497 | -30 | +24 |
| L2\|L1 | 0.32288 | 0.30985 | 0.31497 | -0.00790 | +0.00512 |
| L3\|L2 | 0.75546 | 0.68409 | 0.74649 | -0.00897 | **+0.06239** |

The residual target recovers most of the L3|L2 loss relative to m4-v1
(+0.0624), and L1 is +260 vs Phase 1 with L2 exactly equal.  But L3 is still
-30 and full is -64 vs Phase 1, so the pre-registered negative condition holds.
Stop m4; do not implement wedge/ffl/m3.

## Evidence

- Stage2 run `stage2_5000556deecc47f1a21013f07821771a`, 1000 epochs, single card,
  exit 0; SID `7308c433...`; collision `0.0406168`.
- `gate=1`, L1 strength 0.05, L3 residual active (gain 0.1, target digest
  `76589bf8...`); export `differing_items=0`.
- Stage3 count-only `Dec-12-2026_18-14-33`, 150 epochs, `n_eval=24,772`;
  `test_final` `5d90e1d3...`.
- Stage2 hashes unchanged during Stage3 (`changed=0`).
- No Stage4/R2/replay/second seed.
