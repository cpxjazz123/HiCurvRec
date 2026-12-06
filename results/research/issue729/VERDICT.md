# Issue #729 verdict

**NEGATIVE.** `TIGER_2018_graphrecip_unifiedcurv_rq` scored **2,282** hits at 10 on 24,772 test rows (Recall@10 0.092120), versus `baseline_ref(recip)=2,372` (−90) and `S(recip)=2,402` (−120).

Both branches were active: `c=[−0.99433,−0.99415,+0.49744,+0.18547]`, `g=0.987817`, `σ_-=3.86511`, `σ_+=0.703633`; kernel `0.61024–1.63863` (mean 1.06401), 48.71% enhanced / 51.29% damped edges. Implementation clean: 45 tests, 4-rank DDP, Stage2 collision 0.0421286, Stage3 admission allow, Stage4 PASS, R2 381. No rerun or tuning.
