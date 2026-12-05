## #647 closed: v2 fixes the kernel, gate A passes (2,578 / 24,772)

- Fixed the #646 defect by restoring the #579 two-scale sphere kernel and applying `1 + beta * (1-phi) * g_two_scale`; `_jaccard_phi` now clears self-loops.
- Kernel audit: `kernel_sph_min` 1.033341 (vs 1.044351 v1, 1.034806 #579); `kernel_weight_mean` 0.670548 (vs 0.678300 v1, 0.671892 #579).
- Tests: 49 passed, 1 skipped; grad_check PASS; 4-rank DDP PASS.
- Stage2 run `stage2_6abd195a301040198034b188f81fb585`: collision `0.0352751`; l1_hard_er `20.1473`; SID metrics complete.
- Stage3 `Dec-05-2026_15-47-53`: **2,578 hits, R@10=0.1040691**, gate A PASS (>=2,481).
- Paired: #501 +127, #646 v1 +118, #612 +67, R2 163 +28, R2 123 +12, base_rq +485; #579 still -32.
- Stage4 PASS, archive_ready true; R2 `r2:genrec/347/`.
- Evidence `results/research/issue647/`; commit `f9663b105`.
