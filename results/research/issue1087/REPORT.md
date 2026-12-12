# Issue #1087 report - m4-v1 pilot

## Result: NEGATIVE, stop m4

| metric | m4 Phase 1 | m4-v1 | delta |
|---|---:|---:|---:|
| full hits@10 | 2,021 | **1,970** | **-51** |
| R@10 | 0.0815840 | 0.0795253 | -0.0020588 |
| L1 survived | 10,360 | 11,667 | +1,307 |
| L2 survived | 3,345 | 3,615 | +270 |
| L3 survived | 2,527 | 2,473 | -54 |
| L2\|L1 | 0.32288 | 0.30985 | -0.01303 |
| L3\|L2 | 0.75546 | 0.68409 | **-0.07136** |

The v26 L1 prior transfers (L1/L2 improve), but the L3 curvature-neighbourhood
bias loses conditional L3 conversion and the final full-hit budget.  `full <=
2,021` is the pre-registered negative condition.  Per #1087: stop m4, do not
implement wedge/ffl/m3; use this layer decomposition for diagnosis.

## Stage2

- run `stage2_b5747115b60b41f49881153a3f38edb9`, 1000 epochs, single card,
  global batch 4096, exit 0.
- SID `069719ecc3e33c1e3932ff6d7e30c6fc0c78a7c77630141e0ac70489b84be613`;
  L3 collision `0.0448498`.
- `gate=1`, L1 strength 0.1, L3 bias enabled 0.1; context fingerprint
  `7818203777b9f89a384277d8`; export `differing_items=0`.
- `stage2_metrics/069719...json` written before Stage3; Stage2 hashes unchanged
  during Stage3 (`changed=0`).

## Stage3

- variant `TIGER_2018_graphm4_v1_l3bias_rq`, run `Dec-12-2026_16-57-36`.
- 150 epochs, single card, per-rank 1024, seed 42, beam 20.
- Owner acceptance update (2026-12-12T05:56Z): count-only; only
  `test_final.layer_hits` required.  `stage3_count_only=true`;
  `n_eval=24,772`.
- No Stage4/R2/replay/second seed.

Evidence: `STAGE2_EVIDENCE.json`, `STAGE3_EVIDENCE.json`,
`STAGE3_COMPARISON.json`, `STAGE2_FROZEN_AFTER_TEST.json`.
