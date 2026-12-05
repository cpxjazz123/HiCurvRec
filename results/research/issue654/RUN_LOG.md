# Issue #654 run log

- INFRA_MODE=FROZEN.
- Candidate `stage2_RQ-VAE/TIGER_2018_graphwedge_selftune_rq`; framework copied from `graphcoord/TIGER_2018_graphwedge_rq`.
- Target `97aea3cde9dc37cf02d8d2e5a843f2459df04d9966993d581fafb4b15ed7b878`.
- sigma_full Q10/Q50/Q90/mean `2.6868/3.3210/4.4666/3.5317`; sigma_pos `0.8734/1.1764/1.4440/1.1610`; fallback `0.01179`.
- Kernel min/max/mean `1.0/1.26649/1.11087`; weight mean `0.70387`.
- 49 tests pass; grad_check PASS; 4-rank DDP PASS.
- Stage3 `2,454 / 24,772` R@10 `0.0990635`; gate A FAIL (-27).
- Stage4 `audit_20261205T071713Z` PASS; R2 `r2:genrec/353/`.
- Issue #654 commented and closed.
