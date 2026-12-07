# Issue #832 VERDICT — graphwedge K_geo v21 full chain

**Chain status: Stage2 PASS · C3 allow · Stage3 complete · Stage4 PASS · R2 archived · full comparison reported.**

- Stage3 `test_R@10 = 0.0995479` (**> 0.065 owner threshold**), hits@10 **2,466** / 24,772.
- vs frozen graphwedge baseline #501 (2,451): **+15** (win 499 / loss 484 rows).
- vs v11 #786 (2,569): **−103** (win 398 / loss 501).
- vs #604 (2,611): **−145**; vs #579 (2,610): **−144**.
- vs base_rq 2,093: **+373**; vs R2 163 (2,550): **−84**; vs R2 123 (2,566): **−100**.

Stage4 audit: `PASS`, `archive_ready=true`, `issues=[]`. Independent replay: `reduction_match=true`, `sid_chain=PASS`.
Stage2: SID `b512cb79…`, L1/L2/L3 collision `0.975509/0.349022/0.041322`, occupancy `[243,256,256]`,
`l1_hard_er 19.1359`, P/N/C `0.110609/0.005780/1.38293`, kernel drift `0.0`.

The v20/v21 unified formula on the wedge does **not** reproduce the v20 gain seen on graphm4 (#828): it clears the
frozen #501 baseline but trails v11 by 103 hits; the #830 diagnosis located the remaining gap in the forbidden
`K_- * K_+` edge assignment, and this run confirms no translation of it via the legal kernel.
