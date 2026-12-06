Completed #732 as a **valid negative result**.

- Candidate `TIGER_2018_graphrecip_unifiedcurv_v3_rq` copied from frozen `graphcoord/TIGER_2018_graphrecip_rq`; `model/*.py` byte-identical.
- Two-scale Q25/Q50 kernel: `σ_-f=3.28427`, `σ_-c=3.86511`, `σ_+f=0.53026`, `σ_+c=0.70363`; `K∈[0.61024,1.63867]`, mean `1.03588`, 44.075% enhanced / 55.925% damped.
- 46 tests + 4-rank DDP; Stage2 collision `0.0410200`; SID `21dae88f…`; Stage3 admission allow.
- Stage3: **2,198 / 24,772** (R@10 `0.088729`), versus `baseline_ref(recip)=2,372` (**−174**), `S(recip)=2,402` (**−204**), #729 (**−84**), #730 (**−33**).
- Paired vs #500 +66, #710 +93, #716 +83, #725 +105, #727 +15, `base_rq` +105; vs R2 163 −352, R2 123 −368.
- Layer first-loss: L1 12,926 / L2 7,598 / L3 1,259 / full SID 791; conditional L2|L1 0.35860, L3|L2 0.70363; `er=19.1785`.
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/383/`.

Evidence: `results/research/issue732/`. No tuning, seed sweep, ablation, or replay.
