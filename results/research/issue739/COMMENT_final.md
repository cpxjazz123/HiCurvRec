Completed #739 — **PASS** on the first unified-kernel validation motif.

- Candidate `TIGER_2018_graphwedge_unified_rq`, copied from frozen `graphcoord/TIGER_2018_graphwedge_rq`; `model/*.py` byte-identical.
- Frozen #738 template: `K=exp(g·1.0·tanh(Σ c_k(1−r_k²)))`, `r_k=d_k/Q50(d_k)`; `c=[−0.318715,+0.622218,+0.660948,+0.645086]`, `g=0.405094`; no motif branch, no double-kernel product, no #604 orth head.
- 41 tests + 4-rank DDP; Stage2 collision `0.0302358`; SID `5847fc54…`; `l1_hard_er=17.1277`.
- Stage3: **2,459 / 24,772** (R@10 `0.099265`), **>2,451 by +8 hits**; vs #604 2,611 (−152), #579 2,610 (−151), #647 2,578 (−119), R2 163 2,550 (−91), R2 123 2,566 (−107).
- Layer first-loss: L1 12,860 / L2 7,738 / L3 1,012 / full SID 703; conditional L2|L1 0.35040, L3|L2 0.75755.
- Admission `allow=true` (collision 0.0302; quant-error 0.1131 and effective-rank 9.04 are diagnostic warnings only). Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/385/`**.

Next: `graphm4` with the same template, target `>2,306`; adapter wiring ready. No tuning or template change.
