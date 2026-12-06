Completed #730 as a **valid negative result**.

- Candidate `TIGER_2018_graphrecip_unifiedcurv_v2_rq` copied from frozen `graphcoord/TIGER_2018_graphrecip_rq`; `model/*.py` byte-identical.
- Mixed calibration reused: `c=[−0.99433,−0.99415,+0.49744,+0.18547]`, `g=0.987817`, `σ_-=3.86511`, `σ_+=0.703633`; radial kernel `K=exp(0.5g·tanh((D̃_-²−D̃_+²)−0.25(D̃_-²+D̃_+²−2)))`.
- Kernel range `0.61024–1.63836`, mean `1.06688`, 50.363% enhanced / 49.637% damped; median `(1,1)` exactly 1.
- 46 tests + 4-rank DDP; Stage2 collision `0.0423302`; SID `63c49d51…`; Stage3 admission allow.
- Stage3: **2,231 / 24,772** (R@10 `0.090061`), versus `baseline_ref(recip)=2,372` (**−141**), `S(recip)=2,402` (**−171**), and #729 (**−51**).
- Paired vs #500 +99, #710 +126, #716 +116, #725 +138, #727 +48, `base_rq` +138; vs R2 163 −319, R2 123 −335.
- Layer first-loss: L1 13,218 / L2 7,317 / L3 1,117 / full SID 889; conditional L2|L1 0.36671, L3|L2 0.73637; `er=19.8960`.
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/382/`.

Evidence: `results/research/issue730/`. No tuning, seed sweep, ablation, or replay.
