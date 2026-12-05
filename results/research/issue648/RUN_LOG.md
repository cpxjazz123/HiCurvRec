# Issue #648 run log

- INFRA_MODE=FROZEN.
- Copied framework files from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; mechanism diff from the prior m3 double-kernel, corrected to v2.
- Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_overlapdamp_v2_rq`.
- Target `99c8c95d6fe750f8739e2f720442c75ece11b57bfd7d5164606adf826e41130d`.
- Tests 54 passed; grad_check PASS; DDP world=4 PASS.
- Beta=0 end-to-end equal to `graphm3.build_arrays` on all arrays and content_digest.

## Stage2 (stage2_f88cef28418246508711dca3c7fe1d03)
- 4 ranks, 1000 epochs, final collision `0.0787140`, SID `2369b914…`.
- l1_hard_er `12.4480`; L1 pos `0.090828`; L1 neg `0.0072966`; L3 refinement `1.07149 bits`; distinct L2 `5620`; trigrams `9141`.
- Stage3 started `16:02:53`, pid 620036.
- Stage3 `2,301 / 24,772` R@10 `0.0928871`; gate B FAIL (-167 vs #488).
- Stage4 `audit_20261205T053410Z` PASS; R2 `r2:genrec/348/`.
- Issue #648 commented and closed.
