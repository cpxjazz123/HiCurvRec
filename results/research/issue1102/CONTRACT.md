# Issue #1102 run contract - v40 L1 capacity 512

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v40_l1cap_rq`
- source fix: `bcf91a6755`
- Stage2: single card, global 4096, 1000 epochs, seed 42
- Stage3: single card, per-rank 1024, 150 epochs, seed 42, beam 20, count-only
- Phase1: full 2136; positive if full > 2136
- L1 expectation: L1 hits > 11604; L1 collision < 0.9747
- L1 guard must use k=512; no Stage4/R2/replay/second seed
