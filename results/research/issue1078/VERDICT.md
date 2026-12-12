# Issue #1078 verdict - NEGATIVE_STOP (v33fix)

## Headline

| metric | Phase 1 | v26 | v33fix | v33fix - Phase 1 | v33fix - v26 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | **2,092** | **-44** | **+20** |
| R@10 | 0.0862264 | 0.0836428 | **0.08445019** | -0.0017762 | +0.0008074 |
| L1 survived | 11,604 | 12,290 | **10,596** | **-1,008** | **-1,694** |
| L2 survived | 3,732 | 4,235 | **3,366** | **-366** | **-869** |
| L3 survived | 2,788 | 2,729 | **2,630** | -158 | -99 |
| L3\|L2 | 0.7471 | 0.6444 | **0.7813** | +0.0342 | +0.1369 |

`full` is between v26 and Phase 1, but **L1 and L2 collapsed versus both**. The issue's
negative stop condition (`L1/L2 明显低于 v26`) is met; the line stops here.

## Stage2

- run `stage2_8db7250a2a124f0285c8f9077df7f4c7`; SID sha256 `487bf70628b2c59853f6567493fb6b30da8e32d0207973f493af29ba0770f649`.
- collision `0.04585768998185846`; L1 unique 253; L2 unique 255; L3 unique 256.
- L1/L2 target bitwise Phase-1; L3 target loss final `1.742967606332968e-05`.
- export manifest `differing_items=0`, `tokens_match=true`.

## Stage3

- 150 epochs; run `Dec-12-2026_11-36-52`; `rank_mismatches=0`; trace rows 24,772.
- `test_final.json` sha256 `ef05a940015f3221fb230349320e5602b19d2330cf616c0496102beb5f27bbc5`; checkpoint `5f75d44c6d90a8aa...`.
- Stage2 directory hashes unchanged across Stage3: `STAGE2_FROZEN_AFTER_TEST.json` `changed=0`.

## Decision

**NEGATIVE_STOP.** Do not create a successor arm for this recipe. Stage4/R2/replay/second seed were not run.