## #648 closed: gate B FAIL (-167), mechanism returns to graphwedge

- v2 kernel transplanted unchanged to m3; **zero-curvature equivalence confirmed**: β=0 target arrays are bit-identical to `graphm3.build_arrays` (`raw/coords/mu/sd/valid/item_ids/content_digest`).
- Real kernel audit: `kernel_sph_min 1.000058 <= 1.000063`, max `1.089898 <= 1.094065`, weight mean `1.048225 <= 1.050064`; Jaccard self-loops cleared.
- 54 tests pass; grad_check PASS; 4-rank DDP PASS.
- Stage2 `stage2_f88cef28418246508711dca3c7fe1d03`: collision `0.078714`; l1_hard_er `12.448`; SID metrics complete.
- Stage3 `Dec-05-2026_16-25-41`: **2,301 / 24,772 (R@10 0.0928871)**; gate B threshold 2,468 → **FAIL (-167 vs #488)**.
- Paired: #488 -167, #579 -65, #631 -62, #634 +52, #637 -14, R2 163 -249, R2 123 -265, base_rq +208.
- Stage4 PASS, archive_ready true; R2 `r2:genrec/348/`.
- Verdict: implementation is correct but the mechanism has a negative effect on m3; return to graphwedge and do not stack new mechanisms here. Evidence `results/research/issue648/`; commit `e4ce83b9a`.
