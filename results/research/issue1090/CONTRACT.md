# Issue #1090 run contract - m4-v2 residual pilot

- SID/run: `stage2_5000556deecc47f1a21013f07821771a`
- implementation: `0113a3c08b`
- Stage2: 1000 epochs, single card, global 4096, seed 42
- Stage3: 150 epochs, single card, per-rank 1024, seed 42, beam 20, count-only
- Phase 1 comparison: full 2,021, L1 10,360, L2 3,345, L3 2,527, L3|L2 0.7555
- positive: full > 2,021, L1/L2 >= Phase 1, L3|L2 > 0.6841 (also record vs 0.7555)
- negative: full <= 2,021 or material L1/L2 loss; stop m4
- no Stage4/R2/replay/second seed
