# Issue #730 verdict

**NEGATIVE.** `TIGER_2018_graphrecip_unifiedcurv_v2_rq` scored **2,231** hits at 10 on 24,772 test rows (Recall@10 0.090061), versus `baseline_ref(recip)=2,372` (−141), `S(recip)=2,402` (−171), and #729 (2,282, −51).

The radial envelope was active: `K∈[0.61024,1.63836]`, mean 1.06688, 50.363% enhanced / 49.637% damped; median point exactly 1. Implementation clean: 46 tests, 4-rank DDP, Stage2 collision 0.0423302, admission allow, Stage4 PASS, R2 382. No rerun or tuning.
