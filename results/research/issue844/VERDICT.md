# Issue #844 VERDICT — graphrecip K_geo v23 full chain

**Chain: Stage2 PASS · C3 allow (no warnings) · Stage3 complete · Stage4 PASS · R2 archived. Result: above the frozen baseline, −24 vs v18.**

- Stage3 `hits@10 = 2,289 / 24,772` (**R@10 0.092403 > 0.065**), R@5 0.074600, NDCG@10 0.068187, NDCG@5 0.062449.
- vs frozen recip baseline #719 mean **2,234.33: +54.67** (seeds 2104/2227/2372 → +185/+62/−83).
- vs v18 #818 (2,313): **−24**; vs v9 #772 (2,266): **+23**; vs #729 (2,282): **+7**;
  vs base_rq (2,093): +196; vs R2 163 (2,550): −261; vs R2 123 (2,566): −277.
- first loss L1/L2/L3/full `12,681 / 7,343 / 1,674 / 785`; L2|L1 `0.392689`; L3|L2 `0.647430`.
- Stage2 SID `c321a59e…`; collisions `0.975207/0.375630/0.051905`; occupancy `[246,255,256]`;
  `l1_hard_er 18.9516`; P/N/C `0.111053/0.005860/1.79491`; kernel drift 0.0.
- C3 gate allow=true with **no warnings** (quant 0.0780, rank 7.088).
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; replay `reduction_match=true`, `sid_chain=PASS`; R2 **`r2:genrec/432/`** (51 files).

v23's target was numerically v18 (Procrustes 1.9e-8); the frozen Stage3 run lands 24 hits below v18
and 55 above the baseline mean — a run-level difference, not a formula difference. Receip's L2|L1 is
the strongest in the family (0.3927) while L3|L2 (0.6474) is the weakest, giving the net −24.
