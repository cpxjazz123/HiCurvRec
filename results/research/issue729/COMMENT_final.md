Completed #729 as a **valid negative result**.

- Candidate `TIGER_2018_graphrecip_unifiedcurv_rq` copied from frozen `graphcoord/TIGER_2018_graphrecip_rq`; `model/*.py` byte-identical.
- Mixed calibration: 2 hyperbolic + 2 spherical blocks, `c=[−0.99433,−0.99415,+0.49744,+0.18547]`, `g=0.987817`, `σ_-=3.86511`, `σ_+=0.703633`.
- Unified kernel `K=exp(0.5g·tanh((D_-/σ_-)^2−(D_+/σ_+)^2))`: range `0.61024–1.63863`, mean `1.06401`, 48.71% enhanced / 51.29% damped.
- 45 tests + 4-rank DDP; Stage2 collision `0.0421286`; SID `970f2448…`; Stage3 admission allow.
- Stage3: **2,282 / 24,772** (R@10 `0.092120`), versus `baseline_ref(recip)=2,372` (**−90**) and `S(recip)=2,402` (**−120**).
- Paired vs #500 +150, #710 +177, #716 +167, #725 +189, #727 +99, `base_rq` +189; vs R2 163 −268, R2 123 −284.
- Layer first-loss: L1 12,605 / L2 7,706 / L3 1,380 / full SID 799; conditional L2|L1 0.36665, L3|L2 0.69065; `er=18.4377`.
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/381/`.

Evidence: `results/research/issue729/`. No tuning, seed sweep, ablation, or replay.
