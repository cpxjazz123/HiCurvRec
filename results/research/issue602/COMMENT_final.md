## Issue #602 result: gate A FAIL (negative result), B not started

- Candidate: `TIGER_2018_graphwedge_isocurvassign_rq`.
- Stage2: collision `0.063999` (gate pass), L1/L2/L3 occupancy 232/255/256.
- Stage3: `2,355 / 24,772` hits, `R@10 = 0.095067`; gate A requires `>= 2,481`.
- Paired vs #579: 403 gained, 658 lost, net -255 (delta -1.029 pp).
- First loss: L1 12,352; L2 8,188; L3 1,170; full-SID 707.
- Stage4 audit: PASS, `archive_ready=true`; R2 archive `r2:genrec/300/`.
- The first Stage2 attempt (collision 0.573) was a block-RMS saturation bug;
  corrected to block norm, then SID passed. Gate B `graphm3` was correctly
  skipped because A failed.

Evidence: `results/research/issue602/`.
