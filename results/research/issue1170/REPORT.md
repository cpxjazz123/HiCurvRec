# Issue #1170 report - v62 reciprocal single-card Stage2/3

## Result

**NEGATIVE_VALID / V62_PREFIX_LEAK.** The formal single-card run completed
verified Stage2 and Stage3, but the prefix-anchored L3 diffusion did not clear
the Stage-1 behaviour gate.

| metric | Phase-1 single-card | v62 | delta |
|---|---:|---:|---:|
| L1 hits | 11,604 | **10,364** | **-1,240** |
| L2 hits | 3,732 | 3,134 | -598 |
| L3 hits | 2,788 | 2,391 | -397 |
| full hits | 2,136 | **1,897** | **-239** |
| R@10 | — | 0.07657839496 | — |

Classification: `V62_PREFIX_LEAK` (L1 below the frozen `11,604` guard) and
`NEGATIVE_VALID` (full also below `2,136`). L2 and L3 also regress, so v62 cannot compensate for the L1 loss; v62 is stopped and must not be rerun, tuned, or sent to Stage4/R2.

## Stage2

- run: `stage2_3727f119348042f7bfb443bf51dbb9a2`
- 1000 epochs, single card, `1024×4=4096` global batch, seed 42.
- Actual exported SID SHA:
  `1aed23ed9ba04d4bb173834d37a7a5dd545b0c708d03bd877161acdf7b3cc833`
- G1: `col1=0`, `col2=0`, pass.
- Anchor audit: `4,281` anchors, `0` complete-tuple mismatches; tail L1/L2
  `0/0`; full four-code uniqueness `9,922/9,922`.
- G2 Jaccard: L1/L2/L3 token distributions `1.0/1.0/1.0`; L3 triple `0.294577`.
- L3 collision `0.085567`; quant error `0.428583` (warning); effective rank
  `15.6966` (warning).
- Raw 3-code collision `0.481556`; unique after extension `9,922`.

The framework's plain export-check initially rewrote `item_sids.json` without
the v62 anchor adapter. The v62 adapter's anchor-aware rewrite was applied to
the existing checkpoint (no retraining); the final SID equals the trainer
backup and `STAGE2_MANIFEST` SHA. This is an export-path repair, not a new run.

## Stage3

- run: `Dec-14-2026_05-31-29`, 150 epochs, single card, seed 42, beam 20,
  `COUNT_ONLY=True`, `n_eval=24,772`.
- checkpoint SHA: `1da4ed4bb15bd7a563e9848bea887c83f553a5ab4526cfbd5ca79cf7c8e1b39c`
- layer hits:
  - L1 `10,364` (first loss `14,408`)
  - L2 `3,134` (first loss `21,638`)
  - L3 `2,391` (first loss `22,381`)
  - full `1,897`
  - `L2|L1=0.3023929`; `L3|L2=0.7629228`
- R@10 `0.07657839496`; R@5 `0.06362021637`; NDCG@10 `0.05948957155`.

## Boundary

No Stage4, R2, replay, rerank, inference postprocess, or multi-seed run was
performed. The acceptance result is the single formal run above.
