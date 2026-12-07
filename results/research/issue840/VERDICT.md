# Issue #840 VERDICT — graphm3 K_geo v23 full chain

**Chain: Stage2 PASS · C3 allow (no warnings) · Stage3 complete · Stage4 PASS · R2 archived. Result: v23 beats v13 and v7.**

- Stage3 `hits@10 = 2,414 / 24,772` (**R@10 0.097449 > 0.065**), R@5 0.077345, NDCG@10 0.071436, NDCG@5 0.064917.
- vs frozen m3 baseline #653 mean **2,301.33: +112.67** (seeds 2367/2237/2300 → +47/+177/+114).
- vs v13 #797 (2,344): **+70**; vs v22 #838 (2,254): **+160**; vs v7 #763 (2,377): **+37**;
  vs #579 (2,366): **+48**; vs base_rq (2,093): +321; vs R2 163 (2,550): −136; vs R2 123 (2,566): −152.
- first loss L1/L2/L3/full `12,292 / 8,174 / 1,047 / 845`; L2|L1 `0.345032`; L3|L2 `0.756851`.
- Stage2 SID `2dde0aa6…`; collisions `0.975610/0.429752/0.079016`; occupancy `[242,256,256]`;
  `l1_hard_er 13.2553`; P/N/C `0.091313/0.006889/2.24832`; kernel drift 0.0.
- C3 gate allow=true with **no warnings** (quant 0.0594, rank 4.184).
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; replay `reduction_match=true`, `sid_chain=PASS`; R2 **`r2:genrec/431/`** (52 files).

v23's alpha-gated centering restores the v13 mechanism on m3 and, after the frozen 150-epoch
Stage3, delivers **2,414**: +70 over v13 and **+37 over v7**, the best graphm3 single-kernel result
in this line. The remaining gap to the R2 euclidean baselines (2,550/2,566) and to the #579 expert
line is outside this kernel family.
