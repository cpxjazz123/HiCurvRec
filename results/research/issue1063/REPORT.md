# Issue #1063 report — v26 recip pilot

## Headline

| metric | Phase 1 | v25 | v26 | v26 - Phase 1 |
|---|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,028 | **2,072** | **-64** |
| R@10 | 0.0862264 | 0.0818666 | **0.0836428** | -0.0025836 |
| R@5 | 0.0721783 | 0.0668497 | 0.0704424 | -0.0017358 |
| NDCG@10 | 0.0668476 | 0.0626926 | 0.0657938 | -0.0010538 |
| L1 survived | 11,604 | 10,309 | **12,290** | **+686** |
| L2 survived | 3,732 | 3,325 | **4,235** | **+503** |
| L3 survived | 2,788 | 2,543 | 2,729 | -59 |

**Verdict: NEGATIVE.** v26 fixes L1 (+686 vs Phase 1, +1,981 vs v25) and L2,
but L3 conditional retention collapses (`L3|L2` 0.6444 vs 0.7471), leaving full
hits 64 below Phase 1. The issue's positive criterion is not met; the negative
branch stops the line.

## Stage2

- formal run `stage2_7a169845aa...`; rebound generation `stage2_rebind_62574305873c`
  (weights and SID unchanged; export adapter added to source, no retraining)
- single card, 1000 epochs; SID `6257430587...`; collision 0.0458577
- occupancy L1 242/229, L2 254/309, L3 256/97; P/N/C 851/754/8317
- L1 signal: local 138,154; long-range 92,574; context rows 2,052 (frozen Phase 1
  target valid rows only); weights [0.8468979, 1.1956165]
- frozen target digest `49c1d01c...`

## Stage3

- single card, 150 epochs, seed 42, beam 20; trace `rank_mismatches=0`, 24,772 rows
- `test_final`: R@10 0.0836428; checkpoint `f92f809c...`
- layer hits: L1 12,290; L2 4,235; L3 2,729; full 2,072
- no Stage4/R2/replay/second seed/other motif.

## Evidence

`STAGE2_EVIDENCE.json`, `STAGE3_EVIDENCE.json`, `LAYER_DIAGNOSIS.md`,
`stage3_status_finished.json`, Stage3 trace/test_final paths in evidence.
