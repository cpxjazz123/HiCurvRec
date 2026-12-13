# Issue #1156 contract - v60g single-card real run

- Locked source SHA: `54b6699f0d`.
- Stage2: single GPU, 1000 epochs, micro-batch 1024 x 4 accumulation = global 4096, seed 42, KMeans random_state 42, codebooks 256/256/256.
- Stage3: single GPU, 150 epochs, seed 42, beam 20, `GENREC_COUNT_ONLY=1`, no rerank/replay, no tutorial/lookahead.
- Primary gate: `Phase 1 full=2,136`, `L1=11,604`, `L2|L1=0.321613`, `L3|L2=0.747053`.
- `S_single=2,166` is reference only; primary gate Phase 1.
- Gate 1: export assertion / L1 hits != 11,604 / collapse < 0.7 -> INVALID or COLLAPSE; only fix, no second run.
- Gate 2: L1 == 11,604 and full <= 2,136 -> valid negative.
- Gate 3: full > 2,136 -> positive, keep.
- No Stage4/R2, no multi-seed, no tuning.
