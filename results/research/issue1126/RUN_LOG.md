# Issue #1126 run log

- Read #1126; `INFRA_MODE=FROZEN`; first-stage only, no training.
- Copied frozen base to `TIGER_2018_graphrecip_v52_nestedgate_rq`; removed stale
  tree identity.
- Implemented nested targets and hierarchical loss; target identity at
  `results/research/issue1126/TARGET_IDENTITY.json`.
- Built target: SHA `04fb320f...`, digest `0b1c9092...`, valid 2,052, rank 32,
  beta rows 1,563.
- Target-specific tests 7; full tree **71 passed**.
- No Stage2/SID/Stage3/Stage4/R2/training.
