# Issue #1047 — U4 CACI second segment (recip first, early stop)

## Lock and CACI gate
- Code `9c0ac3d0c6`; `caci.py` `21a57c2c…`; Phase 1 target SHA unchanged.
- Gate on train_ids: L1 distance-change share **0.9925** (label-invariant), index change 0.9938
  (label-sensitive), Chamfer **0.00486**, max center displacement 0.31; kappa 0.6005,
  w 0.6177/0.8294/1.6588, mean 1. Gate PASS (>=5%).

## Stage2 (recip, single card)
| field | value |
|---|---|
| run | `stage2_76cbac2dfbe844a5a147b9267829e2c3` |
| layout | world_size 1, micro 1024, accumulation 4, global **4096** |
| gate | PASSED (2x10 epochs) |
| SID | `2f21c04e…`, 9,922 items |
| L3 collision | **0.0466**; L1/L2 occupancy 254/255/256, max bucket 152/273/124 |
| `l1_hard_er` | **19.1473** (positive 0.11109, negative 0.005802) |
| L2 prefixes / trigrams | 6,251 / 9,460 |
| target | issue500 Phase 1 target, SHA `ece35a2f…` |

## SID admission
`allow=true`, collision 0.0466, quant_error 0.0652, effective_rank 5.483.

## Stage3 (recip, single card, formal)
| field | value |
|---|---|
| generation | `Dec-11-2026_10-38-10` (count-only absent) |
| epochs / world | 150 / 1 |
| gate | PASSED |
| checkpoint SHA | `40555ccb…` |
| `test_recall@10` | 0.0775472 (**1,921 / 24,772**) |
| trace | full in-test trace, 24,772 rows, `rank_mismatches=0`, merged r10 matches test_final |

Layer diagnostics: L1/L2/L3 survival 10,307 / 3,288 / 2,532; L2|L1 0.3190;
L3|L2 0.7701; zero-hit share 0.5839 / 0.8673 / 0.8978; `er=19.1473`.

## Verdict
| metric | value |
|---|---:|
| hits@10 | **1,921** |
| Phase 1 baseline | 2,136 |
| S_single | 2,166 |
| delta vs baseline | **-215** |
| delta vs S_single | **-245** |
| label | **NEGATIVE** |

Paired against the traced baseline: 1,385 shared hits, 536 gained, 751 lost.

**Early stop executed**: no Stage2/Stage3 for m4, wedge, ffl or m3. No Stage4/R2/replay/
multi-seed. CACI is frozen; a new first-segment mechanism issue is required.
