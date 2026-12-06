Completed #741 — **PASS** on the graphwedge K_geo route.

- Candidate `TIGER_2018_graphwedge_geokernel_rq`; `model/*.py` byte-identical.
- K_geo: `K=exp(g·1.0·tanh(S_global+0.2·S_local))`, unsigned `|c_k|/Σ|c|` weights; `S_global=1-(D_full/Q50(D_full))²`, `S_local=Σw_k(1-(d_k/Q50(d_k))²)`.
- Calibration `c=[−0.318715,+0.622218,+0.660948,+0.645086]`, `g=0.405094`; kernel `0.667054–1.388690`, mean `0.966964`, enhanced 49.131% / damped 50.869%.
- 42 tests + 4-rank DDP; Stage2 collision `0.0337634`; SID `07b14794…`; `l1_hard_er=20.3958`.
- Stage3: **2,478 / 24,772** (R@10 `0.100032`), **+27 over baseline 2,451**, **+19 over #739**; vs #604 2,611 (−133), #579 2,610 (−132), #647 2,578 (−100), R2 163 2,550 (−72), R2 123 2,566 (−88).
- First loss: L1 12,134 / L2 8,294 / L3 1,160 / full SID 706; conditional L2|L1 0.34373, L3|L2 0.73297.
- Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/387/`**.

Next: graphm4 with the same K_geo recipe, threshold `>2,306`.
