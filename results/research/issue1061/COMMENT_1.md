## v25 recip pilot result — NEGATIVE

| metric | Phase 1 | v24 | v25 | v25 - Phase 1 |
|---|---:|---:|---:|---:|
| full hits@10 | 2,136 | 1,953 | **2,028** | **-108** |
| R@10 | 0.0862264 | 0.0788390 | 0.0818666 | -0.0043598 |
| L1 survived | 11,604 | 9,957 | **10,309** | **-1,295** |
| L2 survived | 3,732 | 3,229 | 3,325 | -407 |
| L3 survived | 2,788 | 2,515 | 2,543 | -245 |

Stage2: `stage2_ce5f0e8acd48439a8118fffe7749fea4`; SID `3b106fc7...`; collision
0.036585; 1000 epochs; single card. Stage3: same run, 150 epochs, beam 20,
`test_final` R@10 0.0818666; trace `rank_mismatches=0`, 24,772 rows.

v25 recovers 352 of v24's 1,647 lost L1 survivors and +75 full hits, but it is
still below the Phase 1 baseline and does not recover L1 to 11,604. The negative
branch is triggered; no other motif, Stage4, R2, replay, or second seed was run.

Evidence: `results/research/issue1061/` (`STAGE2_EVIDENCE.json`,
`STAGE3_EVIDENCE.json`, `LAYER_DIAGNOSIS.md`, `VERDICT.md`, traces).
