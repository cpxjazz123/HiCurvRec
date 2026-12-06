# Issue #732 verdict

**NEGATIVE.** `TIGER_2018_graphrecip_unifiedcurv_v3_rq` scored **2,198** hits at 10 on 24,772 test rows (Recall@10 0.088729), versus `baseline_ref(recip)=2,372` (−174), `S(recip)=2,402` (−204), #729 (2,282, −84), and #730 (2,231, −33).

The Q25/Q50 kernel was active: four bandwidths `3.284268/3.865111/0.530257/0.703633`, `K∈[0.61024,1.63867]`, mean 1.03588, 44.075% enhanced / 55.925% damped. 46 tests, 4-rank DDP, Stage2 collision 0.0410200, admission allow, Stage4 PASS, R2 383. No rerun or tuning.
