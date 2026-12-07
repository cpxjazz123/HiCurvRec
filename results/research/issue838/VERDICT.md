# Issue #838 VERDICT — graphm3 K_geo v22 full chain

**Chain: Stage2 PASS · C3 allow (no warnings) · Stage3 complete · Stage4 PASS · R2 archived. Result: m3 regression.**

- Stage3 `hits@10 = 2,254 / 24,772` (**R@10 0.090990 > 0.065**), R@5 0.073107, NDCG@10 0.067460, NDCG@5 0.061697.
- vs frozen graphm3 baseline #653 mean **2,301.33: −47.33** (seeds 2367/2237/2300 → −113/+17/−46; **verdict FAIL**).
- vs v13 #797 (2,344): **−90**; vs v7 #763 (2,377): −123; vs #579 (2,366): −112;
  vs base_rq (2,093): +161; vs R2 163 (2,550): −296; vs R2 123 (2,566): −312.
- first loss L1/L2/L3/full `12,092 / 8,270 / 1,177 / 979`; L2|L1 `0.34779`; L3|L2 **`0.73311`**.
- Stage2 SID `5a8bfd79…`; collisions `0.975811/0.438218/0.077706`; occupancy `[240,255,256]`;
  `l1_hard_er 13.5795`; P/N/C `0.096884/0.007135/2.30744`; kernel drift 0.0.
- C3 gate allow=true with **no warnings** (quant 0.0593 in band, rank 4.215 < 8).
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; replay `reduction_match=true`, `sid_chain=PASS`; R2 **`r2:genrec/429/`** (52 files).

The v22 migration did not transfer the wedge gain to graphm3: L1 is actually good (12,092 first-losses,
family best) but L2 collapses (8,270), so the net is 47 hits below the m3 baseline and 90 below v13.
The target-side diagnosis (#837) predicted near-isometry to v13 (Procrustes 0.0081); the Stage3
outcome is run/quantisation-level and negative. §19g forbids reruns/tuning; the result is final.
