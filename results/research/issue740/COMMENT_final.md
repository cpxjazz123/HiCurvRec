Completed #740 — **PASS** on the second unified-kernel validation motif.

- Candidate `TIGER_2018_graphm4_unified_rq`, copied from `graphcoord/TIGER_2018_graphm4_rq`; `model/*.py` byte-identical.
- Frozen #738 template: `K=exp(g·1.0·tanh(Σ c_k(1−r_k²)))`, `r_k=d_k/Q50(d_k)`; all-positive `c=[0.060445,0.308802,0.069431,0.515110]`, `g=0.116375`; no Jaccard damping or double-kernel product.
- 43 tests + 4-rank DDP; Stage2 collision `0.0324531`; SID `4c7f0ef0…`; `l1_hard_er=13.2610`.
- Stage3: **2,364 / 24,772** (R@10 `0.095430`), **>2,306 by +58**; vs #663 2,404 (−40), `base_rq` 2,093 (+271), R2 163 2,550 (−186), R2 123 2,566 (−202).
- First loss: L1 12,523 / L2 8,002 / L3 1,200 / full SID 683; conditional L2|L1 0.34672, L3|L2 0.71745.
- Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/386/`**.

Next: `graphm3` with the same template, threshold `>2,301.33`.
