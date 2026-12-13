# Issue #1140 report - v58 single-card Stage2/3

## Verdict

**NEGATIVE.** `full = 1,708 <= 2,136`; the primary gate did not pass, so m3
gate B was not opened.

| metric | Phase 1 | v54 | v52 | v53 | **v58** |
|---|---:|---:|---:|---:|---:|
| full | 2,136 | 2,013 | 1,957 | 1,725 | **1,708** |
| L1 | 11,604 | 10,605 | 10,024 | 8,589 | **9,074** |
| L2 | 3,732 | 3,286 | 2,889 | 2,521 | **2,658** |
| L3 | 2,788 | 2,588 | 2,464 | 2,159 | **2,141** |
| L2\|L1 | 0.3216 | 0.3099 | 0.2882 | 0.2935 | **0.2929** |
| L3\|L2 | 0.7471 | 0.7876 | 0.8529 | 0.8564 | **0.8055** |
| recall@10 | 0.086226 | 0.081261 | 0.079001 | 0.069635 | **0.068949** |

`full -428` vs Phase 1; `L1 -2,530`, `L2 -1,074`, `L3 -647`.

## Stage2

- run `stage2_6090b8f8cc6c47e39ba20f3d31df51e7`, single card, 1000 epochs,
  world_size 1, global batch 4096, gradient accumulation 4, seed 42.
- target gate PASS; target SHA `e49da2f5...`; collision `0.0460593`.
- occupancy L1 `253/153`, L2 `256/279`, L3 `256/108`.
- SID SHA `e74835f028eb...`; export manifest and archive binding recorded.
- `stage2_changed=0`; manifest check exit 0.

## Stage3

- single card, 150 epochs, beam 20, deterministic, `GENREC_COUNT_ONLY=1`.
- first-loss L1 `15,698`, L2 `22,114`, L3 `22,631`.
- stage3 checkpoint `9f298895...`; trainer `80bf54f1...`.
- no trace/prediction archive; no replay.

## Boundary

One training run per stage; no Stage4/R2/replay/multi-seed/tuning. The result
closes this version; the next hypothesis must move to the operator/loss side,
not a new curvature formula or higher beta.
