# Issue #650 run log

- INFRA_MODE=FROZEN.
- Candidate `stage2_RQ-VAE/TIGER_2018_graphwedge_formangate_rq`; framework copied from `graphcoord/TIGER_2018_graphwedge_rq`, mechanism diff applied.
- Target `a2a0e33d162a0b1f521805b49fa8cb875d377127049db06bbedc2984e0a7d247`.
- Forman Q10/Q50/Q90/mean `-503/-109/-26/-184.255`; bridge share `0.999983`.
- Kernel min/max/mean `1.0/1.2670807/1.1522387`; weight mean `0.6718894`.
- 48 tests pass; grad_check PASS; 4-rank DDP PASS.

## Stage2 (stage2_e57410f357644aafb6c488a2bb3e8b75)
- 4 ranks, 1000 epochs, collision `0.0393066`, SID `1d88828e…`.
- l1_hard_er `20.7474`; L1 pos `0.125464`; L1 neg `0.0060472`; L3 refinement `0.866274 bits`; distinct L2 `6436`; trigrams `9532`.
- Stage3 started `16:49:11`, pid 1065011.
- Stage3 `2,442 / 24,772` R@10 `0.0985790`; gate A FAIL (-39).
- Stage4 `audit_20261205T060016Z` PASS; R2 `r2:genrec/349/`.
- Issue #650 commented and closed.
