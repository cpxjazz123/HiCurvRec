# Issue #1098 run contract - v39 node potential pilot

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v39_nodepot_rq`
- implementation fix: `fdc1fc7b60`
- Stage2: single card, global 4096 (micro 1024 + accum 4), 1000 epochs, seed 42,
  KMeans random_state 42
- Stage3: single card, per-rank 1024, 150 epochs, seed 42, beam 20, count-only
- Phase1: full 2,136; positive: full > 2,136; negative: full <= 2,136
- L1 loss target <=100 (diagnostic); full L1/L2/L3 layer report required
- no Stage4/R2/replay/second seed
