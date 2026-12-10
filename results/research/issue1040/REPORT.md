# Issue #1040 — U2 CALK second segment (recip first, early stop)

## Lock
- Code SHA `9d13c79cca`; `git diff 9d13c79cca..HEAD -- stage2_RQ-VAE tools stage3_T5Train assets` empty.
- `results/research/issue500/motif_recip_coords.npz` SHA-256 matches the issue table.
- `calk.py` `fe235ab8…`; `model/*.py` 20/20 zero diff (issue #1041).

## Stage2 (recip, single card)
| field | value |
|---|---|
| run | `stage2_1f57bfb4fa9c4813b5cd2dd009fc0e0b` |
| wall | 144.0 s, 1000 epochs, exit 0 |
| layout | world_size 1, micro 1024, accumulation 4, global **4096** |
| determinism gate | PASSED (2x10 epochs) |
| SID | `c59f8d68…`, 9,922 items |
| L3 collision | **0.0545**; L1/L2 occupancy 253/256/256, max bucket 148/255/100 |
| `l1_hard_er` | **19.0853** (positive 0.11000, negative 0.005764) |
| L2 prefixes / trigrams | 6,259 / 9,381 |
| CALK | kappa 0.6005; w 0.6177 / 0.8294 / 1.6588; 1,776 unique; enhanced 0.4074; mean 1; target unchanged |

## SID admission
`allow=true`, collision 0.0545 < 0.40, quant_error 0.0720, effective_rank 6.777.

## Stage3 (recip, single card, formal)
| field | value |
|---|---|
| generation | `Dec-11-2026_07-06-12` (count-only absent) |
| epochs / world | 150 / 1 |
| determinism gate | PASSED |
| checkpoint SHA | `29f1517c…` |
| `test_recall@10` | 0.0832391 (**2,062 / 24,772**) |
| trace | full in-test trace, 24,772 rows, `rank_mismatches=0`, merged r10 matches test_final |

Layer diagnostics: L1/L2/L3 survival 11,111 / 3,613 / 2,749; L2|L1 0.3252; L3|L2 0.7609;
zero-hit share 0.5515 / 0.8541 / 0.8890; `er=19.0853`.

## Verdict
| metric | value |
|---|---:|
| hits@10 | **2,062** |
| Phase 1 baseline | 2,136 |
| S_single | 2,166 |
| delta vs baseline | **-74** |
| delta vs S_single | **-104** |
| label | **NEGATIVE** |

Paired against the traced baseline generation: 1,487 shared hits, 575 gained, 649 lost.
CALK improves over U1b on recip (1,745 → 2,062, +317) but remains below Phase 1.

**Early stop executed**: no Stage2/Stage3 for m4, wedge, ffl or m3. No Stage4/R2/replay/
multi-seed. A next-version first-segment mechanism issue is required; CALK is not to be
tuned or re-parameterised.
