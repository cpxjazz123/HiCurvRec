## #663 closed: v2 gives +98 on graphm4

- v2 kernel transplanted unchanged to the 4-ring motif; β=0 target arrays are bit-identical to `graphm4.build_arrays`.
- m4 kernel min/max/mean `1.01179/1.05848/1.03334`; weight mean `1.03334`; β+ `0.059946`.
- 50 tests pass; grad_check PASS; 4-rank DDP PASS.
- Stage2 `stage2_a11de57175f94d33bc3e3bb55e5cd13b`: collision `0.0328563`; l1_hard_er `14.1044`.
- Stage3 `Dec-05-2026_19-19-28`: **2,404 / 24,772 (R@10 0.0970451)**; m4 baseline `2,306` → **+98 (positive gain)**.
- Paired: #495 +98, #501 -47, #647 -174, #579 -206, R2 163 -146, R2 123 -162, base_rq +311.
- Stage4 PASS, archive_ready true; R2 `r2:genrec/354/`.
- Verdict: m4 passes stage two with positive gain; next is `graphffl`. Evidence `results/research/issue663/`; commit `000efadd2`.
