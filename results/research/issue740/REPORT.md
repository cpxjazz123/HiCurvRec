# Issue #740 — graphm4 unified-kernel validation

- Candidate `TIGER_2018_graphm4_unified_rq`, copied from `graphcoord/TIGER_2018_graphm4_rq`; `model/*.py` byte-identical.
- Frozen #738 template: `K=exp(g·1.0·tanh(Σ c_k(1−r_k²)))`, `r_k=d_k/Q50(d_k)`; all-positive `c=[0.060445,0.308802,0.069431,0.515110]`, `g=0.116375`.
- 43 tests, 4-rank DDP; Stage2 collision `0.0324531`, SID `4c7f0ef0…`, `l1_hard_er=13.2610`.
- Stage3 `Dec-06-2026_17-04-21`, 150/150, 1024/rank, beam 20: **2,364 / 24,772** (R@10 `0.0954303`), **+58 over baseline_ref 2,306**.
- Comparisons: #663 2,404 (−40), `base_rq` 2,093 (+271), R2 163 2,550 (−186), R2 123 2,566 (−202).
- First loss: L1 12,523 / L2 8,002 / L3 1,200 / full SID 683; cond L2|L1 0.34672, L3|L2 0.71745.
- Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/386/`**.
- **PASS** on threshold `>2,306`; next `graphm3` threshold `>2,301.33`.
