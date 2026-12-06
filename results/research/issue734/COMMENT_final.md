Completed #734 as a **valid negative result**.

- Candidate `TIGER_2018_graphrecip_unifiedcurv_v4_rq` copied from frozen `graphcoord/TIGER_2018_graphrecip_rq`; `model/*.py` byte-identical.
- Free-sign 4-block calibration: `c=[0.578157,0.423478,0.673045,0.504241]`, `g=0.974400`, `sigmas=[0.443335,0.572467,0.518627,0.558200]`.
- Per-block kernel `K=exp(g·tanh(Σ_k(−c_k)(d_k²/σ_k²−1)))`: range `0.37742–2.57999`, mean `1.04948`, 45.472% enhanced / 54.528% damped.
- 46 tests + 4-rank DDP; Stage2 collision `0.0494860`; SID `03493775…`; Stage3 admission allow.
- Stage3: **2,227 / 24,772** (R@10 `0.089900`), versus `baseline_ref(recip)=2,372` (**−145**), `S(recip)=2,402` (**−175**), #729 (**−55**), #730 (**−4**), #732 (**+29**).
- Paired vs #500 +95, #710 +122, #716 +112, #725 +134, #727 +44, `base_rq` +134; vs R2 163 −323, R2 123 −339.
- Layer first-loss: L1 13,041 / L2 7,368 / L3 1,184 / full SID 952; conditional L2|L1 0.37192, L3|L2 0.72863; `er=19.0466`.
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/384/`.

Evidence: `results/research/issue734/`. No tuning, seed sweep, or ablation. An initial Stage3 launch with a transient 4096 batch is excluded and discarded; the formal audited run uses 1024/rank, global 4096.
