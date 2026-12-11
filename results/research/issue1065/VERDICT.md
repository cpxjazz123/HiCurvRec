# Issue #1065 — final verdict

## Headline

**NEGATIVE.** v27 full hits@10 = **1,904** vs Phase 1 **2,136** (-232) and v26
**2,072** (-168). L3 survived 2,538 vs 2,788 (-250); `L3|L2` 0.6501 vs 0.7471
(-0.0970). L1 11,717 (+113 vs Phase 1) and L2 3,904 (+172) remain above Phase 1
but below v26 (L1 -573, L2 -331).

## Layer diagnosis

| layer | Phase 1 | v26 | v27 |
|---|---:|---:|---:|
| L1 | 11,604 | 12,290 | 11,717 |
| L2 | 3,732 | 4,235 | 3,904 |
| L3 | 2,788 | 2,729 | 2,538 |
| full | 2,136 | 2,072 | 1,904 |
| L2\|L1 | .32161 | .34459 | .33319 |
| L3\|L2 | .74705 | .64439 | .65010 |

The gated L3 cost bias did not recover conditional retention and disturbed the
L1/L2 trajectory despite leaving their code paths unchanged. Negative branch:
no other motif, Stage4, R2, replay, second seed, or repeated run.

## Acceptance

| id | requirement | evidence | status |
|---|---|---|---|
| C1 | v27 tree only; model 4/4 | #1064 manifest; no model edit | PASS |
| C2 | Stage2 single card, 1024×4, 1000 epochs, seed 42 | `STAGE2_EVIDENCE.json`; native log | PASS |
| C3 | SID/collision/occupancy/P-N-C/L1-L3 signal/local-long | `STAGE2_EVIDENCE.json`; layer record | PASS |
| C4 | Stage3 single card 1024, 150 epochs, seed 42, beam 20, same run | `STAGE3_EVIDENCE.json`; trace manifest | PASS |
| C5 | final metrics and layer hits | `STAGE3_EVIDENCE.json`; `LAYER_DIAGNOSIS.md` | PASS |
| C6 | compare 2,136; negative stop | this file | PASS (NEGATIVE) |
| C7 | no Stage4/R2/replay/second seed/other motifs | run log | PASS |
| C8 | evidence directory | `results/research/issue1065/` | PASS |

The L3 cost-bias route is negative; the next implementation should avoid
perturbing the v26 L1/L2 trajectory, e.g. a post-L2/refinement-stage mechanism.
