# Issue #1065 report — v27 recip pilot

## Headline

| metric | Phase 1 | v26 | v27 | v27 - Phase 1 |
|---|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | **1,904** | **-232** |
| R@10 | 0.0862264 | 0.0836428 | **0.0768610** | -0.0093654 |
| R@5 | 0.0721783 | 0.0704424 | 0.0645083 | -0.0076700 |
| NDCG@10 | 0.0668476 | 0.0657938 | 0.0600874 | -0.0067602 |
| L1 survived | 11,604 | 12,290 | 11,717 | +113 |
| L2 survived | 3,732 | 4,235 | 3,904 | +172 |
| L3 survived | 2,788 | 2,729 | 2,538 | -250 |

**Verdict: NEGATIVE.** The gated L3 bias does not restore L3|L2 (0.6501 vs
0.7471) and reduces L1/L2 relative to v26; full is 232 below Phase 1 and 168
below v26. The issue's positive criterion fails; negative branch stops.

## Stage2

- run `stage2_b1879720c2204a1e923a03212d9de622`; single card, 1000 epochs
- SID `e571c60c...`; collision 0.0446483; target digest `49c1d01c...`
- occupancy L1 254/239, L2 255/254, L3 256/102; P/N/C 851/754/8317
- L1 signal unchanged from v26; L3 gate context 1,026 rows, gate mean 0.4622,
  gate max 1.0; local/long edges 142,348/88,380

## Stage3

- single card, 150 epochs, seed 42, beam 20; trace `rank_mismatches=0`, 24,772 rows
- `test_final`: R@10 0.0768610; checkpoint `1d1e0cae...`
- layer hits: L1 11,717; L2 3,904; L3 2,538; full 1,904
- no Stage4/R2/replay/second seed/other motif.
