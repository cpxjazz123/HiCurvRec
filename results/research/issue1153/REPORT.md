# Issue #1153 report - v60e prefix-frozen residual shape, single card

## Outcome

**INVALID FOR THE PREFIX-FROZEN CLAIM; NEGATIVE ON RETRIEVAL.**

Stage2 completed the 1000-epoch single-card protocol. Stage3 completed 150
epochs with `GENREC_COUNT_ONLY=1`. Full hits@10 are **1,982**, below Phase 1
(2,136) and S_single (2,166). The final exported SID also lost 1,057 Phase-1 L1
assignments, so the prefix-freeze condition is not satisfied by the table Stage3
read.

## Stage2

| field | value |
|---|---|
| run_id | `stage2_87a13b832eca4cce953802efa8f08898` |
| status / exit | completed / 0 |
| epochs | 1000 |
| protocol | single card, `world_size=1`, per-rank 4096, global 4096, seed 42 |
| final raw collision | 0.069341 |
| final SID | `dc17d011211f543aa3ade5ef1b504ade65dde4bb9c5352b93f76c0e5ef357ad7` |
| checkpoint | `8ab810a62015984a65d27ebafd0f429feb2c4c857164e7ecff87b70655d08065` |
| archive binding | `0bd95d567a0dc160b64a58385624209b79c26437b6ce4d04ba00d670fc0373db` |
| last collapse ratio | 0.914736 (min 0.911995) |
| collapse | none |
| wall | 149.5 s |

Stage2 SID layers: L1 unique 248, L2 prefix unique 5,642, L3 trigram unique
9,230, full 9,922; L3 collision 0.069744.

## L1 freeze audit

| table | SHA | L1 equal to Phase 1 SID |
|---|---|---:|
| Phase-1 SID | `221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0` | 9,922/9,922 |
| trainer table | `cadd88dee2cfb4edb2890dba7af320fbcdf6e5656440bc2c63bfa793f4d1bef7` | **9,922/9,922** |
| final export | `dc17d011211f543aa3ade5ef1b504ade65dde4bb9c5352b93f76c0e5ef357ad7` | **8,865/9,922** |

`export_manifest.json` records `original_differing_items=1,057`,
`rewritten_from_checkpoint=true`. The generic re-export uses the tree's plain
`get_indices`, not the v60 frozen-L1 wiring, so it rewrote the table. This is a
mechanism/framework boundary failure; it is not repaired or hidden.

## Stage3

| metric | Phase 1 | v60e | delta |
|---|---:|---:|---:|
| hits@10 (`full`) | 2,136 | **1,982** | **-154** |
| L1 hits | 11,604 | **10,791** | **-813** |
| L2\|L1 | 0.3216 | 0.291261 | -0.030339 |
| L3\|L2 | 0.7471 | 0.792237 | +0.045137 |
| L2 hits | - | 3,143 | - |
| L3 hits | - | 2,490 | - |
| L1 first-loss | - | 13,981 | - |
| L2 first-loss | - | 21,629 | - |
| L3 first-loss | - | 22,282 | - |

- R@5 / R@10: `0.06693040529630227` / `0.08000968835782335`
- n_eval: 24,772; hits@10 = 1,982
- Stage3 checkpoint: `8a9b9880c28c6b18c560eee10d9e33407677f768f3d919c5ff9eeada363a6a0c`
- Stage3 world size 1; 150/150 epochs; `stage3_count_only=true`
- `test_final.json` SHA: `24c815217b8421a811730e5b0ababed8205cb241095f31c50a60b4d8d46d7253`
- no `decode_trace*`, predictions, replay or Stage4/R2 artifacts.

## Interpretation

1. The Stage3 measurement is valid as a COUNT_ONLY measurement of the final SID.
2. The prefix-frozen mechanism was not evaluated as designed because the final
   table changed 1,057 L1 assignments; L1 hits fell by 813 and the full hit count
   by 154.
3. Even taking the final table as-is, full is below Phase 1 and S_single; the
   Stage-2 curvature channel is negative. The L2|L1 improvement does not
   translate into full hits.
4. No Stage3 rerank, no Stage4, no R2, no seed repeat, no tuning.
