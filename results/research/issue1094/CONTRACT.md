# Issue #1094 run contract - v38 two-hop pilot

- SID/run: `stage2_48c40d2d07154d268f946137832efaa6`
- implementation: `0b22547f87`
- Stage2: 1000 epochs, single card, global 4096, seed 42
- Stage3: 150 epochs, single card, per-rank 1024, seed 42, beam 20, count-only
- Phase1: full 2,136; v36 reference: full 2,142, L1 13,141, L2 4,723, L3 3,101, L3|L2 0.6566
- positive: full > 2,136; negative: full <= 2,136; always record layer diagnosis
- no Stage4/R2/replay/second seed
