# Issue #848 VERDICT — graphffl K_geo v23 directed full chain

**Chain: Stage2 PASS · C3 allow (quant warning) · Stage3 complete · Stage4 PASS · R2 archived. Above the baseline; below v18/v9.**

- Stage3 `hits@10 = 2,292 / 24,772` (**R@10 0.092524 > 0.065**), R@5 0.075044, NDCG@10 0.069756, NDCG@5 0.064159.
- vs frozen ffl baseline #700 mean **2,279.00: +13.00** (seeds 2307/2206/2324 → −15/+86/−32).
- vs v18 #822 (2,306): **−14**; vs v9 #774 (2,437): **−145**; vs #683 (2,321): **−29**;
  vs base_rq (2,093): +199; vs R2 163 (2,550): −258; vs R2 123 (2,566): −274.
- first loss L1/L2/L3/full `13,600 / 7,493 / 691 / 696`; L2|L1 `0.329305`; L3|L2 **`0.812177`** (family-best deep structure).
- Stage2 SID `0679167b…`; collisions `0.974400/0.268494/0.024995`; occupancy `[254,256,256]`;
  `l1_hard_er 11.2370`; P/N/C `0.058978/0.005249/2.86964`; kernel drift 0.0.
- C3 gate allow=true (warning: quant 0.1099 > 0.100; rank 7.736 < 8).
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; replay `reduction_match=true`, `sid_chain=PASS`.

v23's target was bit-identical to v20/v9 (sha e2db5b28), yet the frozen Stage3 run lands at 2,292 —
145 below v9's 2,437 and 14 below v18 — a run-level difference, not a formula difference. The L1
first-loss is the family's worst (13,600) while L3/full are the best (691/696), so the deep code
structure is strong but the first-level split dominates the net result.
