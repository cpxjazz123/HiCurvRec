# Issue #734 verdict

**NEGATIVE.** `TIGER_2018_graphrecip_unifiedcurv_v4_rq` scored **2,227** hits at 10 on 24,772 test rows (Recall@10 0.089900), versus `baseline_ref(recip)=2,372` (−145), `S(recip)=2,402` (−175), #729 (2,282, −55), and #730 (2,231, −4). It is +29 over #732 (2,198).

The per-block kernel was active: `c=[0.578157,0.423478,0.673045,0.504241]`, `g=0.974400`, `sigmas=[0.443335,0.572467,0.518627,0.558200]`, `K∈[0.37742,2.57999]`, mean 1.04948, 45.472% enhanced / 54.528% damped. Implementation clean: 46 tests, 4-rank DDP, Stage2 collision 0.0494860, admission allow, Stage4 PASS, R2 384. No tuning or seed sweep.
