## #654 closed: self-tuned bands miss gate A (-27)

- Per-node band `sigma_u` = 3rd local graph-neighbour distance; `sigma_uv=sqrt(sigma_u sigma_v)`; `rho=Q50/Q25`.
- `sigma_full` Q10/Q50/Q90/mean `2.6868/3.3210/4.4666/3.5317`; `sigma_pos` `0.8734/1.1764/1.4440/1.1610`; fallback share `0.01179`.
- Kernel min/max/mean `1.0/1.26649/1.11087`; weight mean `0.70387`.
- 49 tests pass; grad_check PASS; 4-rank DDP PASS.
- Stage2 `stage2_e65dfe5e2c0f4b59928e7d64b58c12b4`: collision `0.0347712`; l1_hard_er `17.3600`.
- Stage3 `Dec-05-2026_18-08-20`: **2,454 / 24,772 (R@10 0.0990635)**; gate A `2,481` → **FAIL (-27)**.
- Paired: #501 +3, #650 +12, #647 -124, #579 -156, R2 163 -96, R2 123 -112, base_rq +361.
- Stage4 PASS, archive_ready true; R2 `r2:genrec/353/`.
- Verdict: implementation correct; self-tuning is effectively the open-wedge baseline and does not clear gate A. Retire the mechanism. Evidence `results/research/issue654/`; commit `b8c00354e`.
