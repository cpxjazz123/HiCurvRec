# v62 V62_PREFIX_LEAK review

## Outcome

`v62_prefanchor_l3diff` is **NEGATIVE_VALID / V62_PREFIX_LEAK** and is stopped.
The single formal run used Stage2 `stage2_3727f119348042f7bfb443bf51dbb9a2`
(1000 epochs, single card, global batch `4096`, seed 42) and Stage3
`Dec-14-2026_05-31-29` (150 epochs, single card, seed 42, beam 20,
`COUNT_ONLY=1`).

| layer | Phase-1 | v62 | delta | first-loss |
|---|---:|---:|---:|---:|
| L1 | 11,604 | **10,364** | **-1,240** | 14,408 |
| L2 | 3,732 | 3,134 | -598 | 21,638 |
| L3 | 2,788 | 2,391 | -397 | 22,381 |
| full | 2,136 | **1,897** | **-239** | — |

`R@10 = 0.07657839496`; `L2|L1 = 0.3023929`; `L3|L2 = 0.7629228`.

## Structural result

Anchoring 80% of visible-degree mass froze `4,281` complete SIDs. Only `155`
tail target rows moved (`tail_moved_fraction = 0.0274773976`,
`tail_relative_target_norm = 0.0556996587`). The L1 loss halved relative to v61
(`-2,193` -> `-1,240`) but still breached the `11,604` guard; full also failed
`2,136`.

The result confirms that the shared Stage3 T5 vocabulary/decoder can still
disturb the first hop when only low-exposure tail L3 tokens move. With
`COUNT_ONLY`, per-query attribution is `ATTRIBUTION_UNDERPOWERED`; no query-level
claim is made.

## G1/G2/export

- G1 `col1=0`, `col2=0`; anchor rows complete four-code mismatches `0`;
  tail L1/L2 `0/0`; full four-code unique `9,922/9,922`.
- G2 token distribution Jaccard `1.0/1.0/1.0`; L3 triple Jaccard `0.294577`;
  L3 triple unique `9,073`, collision `0.085567`.
- Occupancy unique/max bucket: L1 `248/156`, L2 `255/251`, L3 `256/524`.
- Final SID SHA `1aed23ed9ba04d4bb173834d37a7a5dd545b0c708d03bd877161acdf7b3cc833`.
- Stage3 checkpoint SHA `1da4ed4bb15bd7a563e9848bea887c83f553a5ab4526cfbd5ca79cf7c8e1b39c`.

## Export-path reconciliation

The framework's plain `export_check` rewrite initially replaced the anchor-aware
SID with 4,232 differing rows. The v62 adapter (`extend_anchor_collisions`) was
invoked on the existing checkpoint without retraining; the final SID equals the
trainer backup and `STAGE2_MANIFEST.json`. Tool SHA used for the correction:
`de17f784eae24c496b4701558be8053e8876f58c28a04ed3c26c7b387dd3b895`.

## Freeze

v62 and the existing curvature line are frozen. No rerun, tuning (including the
80% constant), expanded run, Stage3 rerank/postprocess, Stage4/R2, replay, or
multi-seed run is permitted.
