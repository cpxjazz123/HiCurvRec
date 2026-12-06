# Issue #727 verdict

**NEGATIVE.** Candidate `TIGER_2018_graphrecip_overlapdamp_v2_rq` scored **2,183** hits at 10 on 24,772 test rows (Recall@10 0.088124), versus `baseline_ref(recip)=2,372` (−189) and `S(recip)=2,402` (−219).

The mechanism was active: fitted `c` all positive, gain 0.974400, `β₊=0.655815`, kernel weights 1.03103–1.57893 (mean 1.32517). There was no negative-curvature branch (`β₋=0`). The migration therefore tested only overlap-damped spherical cohesion; it did not pass.

Implementation evidence is clean: 44 tests, 4-rank DDP, Stage2 collision 0.044648, Stage3 admission allow, Stage4 PASS, R2 380. No rerun or tuning.
