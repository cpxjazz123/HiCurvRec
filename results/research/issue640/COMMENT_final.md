## #640 closed: kappa math fixed; gate A still missed by 48

- Fixed all three audited defects: unified exact `mobius_add`, removed incorrect `tanh`/`atan` input clamps. New inverse-zero and exp/log round-trip tests pass for `kappa in {-0.4,-0.05,0,0.05,0.4}` / `{-0.4,0,0.4}`.
- Stage3 `2,433 / 24,772` (`R@10=0.0982157`), gate A `2,481` **FAIL** (-48); vs #501 `-18`, vs #612 `-78`, vs #579 `-177`.
- The fix improves over defective #638: `+89` hits, collision `0.0477 -> 0.0307`, full-SID `1,289 -> 706`.
- Final `kappa=0.00010064` (near zero), so the corrected tangent residual still does not reproduce the Euclidean baseline end-to-end; remaining gap is pipeline equivalence.
- Stage2 collision `0.030740`; Stage4 PASS; R2 `r2:genrec/341/`. Evidence `results/research/issue640/`.
