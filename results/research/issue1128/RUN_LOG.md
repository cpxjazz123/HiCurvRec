# Issue #1128 run log

- Read #1128; `INFRA_MODE=FROZEN`; first-stage only, no training.
- Created `TIGER_2018_graphrecip_v53_coarseL1_rq` from the v52 tree, resetting
  L2/L3 targets to Phase1 Z.
- Built target: SHA `6d3f6ab2...`, digest `0b943123...`, valid 2,052, rank 32,
  beta rows 1,563.
- Target-specific tests 7; full tree **71 passed**.
- No Stage2/SID/Stage3/Stage4/R2/training.
