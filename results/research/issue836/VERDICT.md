# Issue #836 VERDICT — graphwedge K_geo v22 full chain

**Chain: Stage2 PASS · C3 allow · Stage3 complete · Stage4 PASS · R2 archived · paired report.**

- Stage3 `hits@10 = 2,497 / 24,772` (**R@10 0.100799 > 0.065**); R@5 0.080656; NDCG@10 0.073361; NDCG@5 0.066875.
- vs frozen baseline #501 (2,451): **+46** (win 508 / loss 462).
- vs v21 #832 (2,466): **+31** (win 457 / loss 426).
- vs v11 #786 (2,569): **−72** (win 380 / loss 452); vs #604 (2,611): −114; vs #579 (2,610): −113.
- vs base_rq (2,093): +404; vs R2 163 (2,550): −53; vs R2 123 (2,566): −69.
- first loss L1/L2/L3/full `12,474 / 7,727 / 1,268 / 806`; L2|L1 `0.371686`; L3|L2 **`0.722599`** (best of the wedge family).
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; replay `reduction_match=true`, `sid_chain=PASS`.
- Stage2: SID `f7d1faf4…`; collisions `0.975106/0.355170/0.041927`; occupancy `[247,256,256]`;
  `l1_hard_er 15.3925` (lowest of the wedge family); P/N/C `0.091999/0.005977/2.16787`; kernel drift 0.0.

v22 improves over v21 by 31 hits and has the best L3|L2 and l1_hard_er of the wedge family, but its L1
first-loss (12,474) is still above v11's 12,191, leaving the net −72 vs v11. The #579 gap remains the
forbidden `K_- * K_+` edge assignment (#830/#834).
