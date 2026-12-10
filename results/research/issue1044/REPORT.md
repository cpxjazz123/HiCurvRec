# Issue #1044 — U3b TR-CBT second segment (recip first, early stop)

## Lock
- Code `88bafb6df0`; code-path diff to HEAD empty.
- `trcbt.py` `67d1b31229903328c6a1c59533c856ac8f00bda292d8f109c55b40c8bf318256`; target `recip_trcbt_target.npz` SHA matches the issue table.
- TR-CBT audit: kappa 0.6005; log_s [-0.14903, -0.14903, 0.14903, 0.14903]; alpha 0.99356; orthogonal Procrustes 0.149851; raw delta 0.150000; distinct scales 2; sum log s 0.0000.

## Stage2 (recip, single card)
| field | value |
|---|---|
| run | `stage2_bbea4a65f4b346c2b5d1a57679ef4486` |
| layout | world_size 1, micro 1024, accumulation 4, global **4096** |
| gate | PASSED (2x10 epochs) |
| SID | `e18e72cf…`, 9,922 items |
| L3 collision | **0.0483**; L1/L2 occupancy 252/255/256, max bucket 166/267/92 |
| `l1_hard_er` | **19.1129** (positive 0.11045, negative 0.005779) |
| L2 prefixes / trigrams | 6,348 / 9,443 |
| target | issue1043 recip target, digest `99c06793…` |

## SID admission
`allow=true`, collision 0.0483, quant_error 0.0661, effective_rank 5.586.

## Stage3 (recip, single card, formal)
| field | value |
|---|---|
| generation | `Dec-11-2026_08-59-19` (count-only absent) |
| epochs / world | 150 / 1 |
| gate | PASSED |
| checkpoint SHA | `cae84ee9…` |
| `test_recall@10` | 0.0792427 (**1,963 / 24,772**) |
| trace | full in-test trace, 24,772 rows, `rank_mismatches=0`, merged r10 matches test_final |

Layer diagnostics: L1/L2/L3 survival 10,629 / 3,322 / 2,565; L2|L1 0.3125;
L3|L2 0.7721; zero-hit share 0.5709 / 0.8659 / 0.8965; `er=19.1129`.

## Verdict
| metric | value |
|---|---:|
| hits@10 | **1,963** |
| Phase 1 baseline | 2,136 |
| S_single | 2,166 |
| delta vs baseline | **-173** |
| delta vs S_single | **-203** |
| label | **NEGATIVE** |

Paired against the traced baseline generation: 1,397 shared hits, 566 gained, 739 lost.

**Early stop executed**: no Stage2/Stage3 for m4, wedge, ffl or m3. No Stage4/R2/replay/
multi-seed. U3/U3b is frozen; a new first-segment mechanism issue is required.
