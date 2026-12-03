## Issue #545 — Stage2 complete

**Run** `stage2_289b7bbad1dd46cdb70844d82d65f6bc`, exit 0, four ranks, 1000 epochs, global batch 4096,
cwd/result under `results/stage2_RQ-VAE/_runs/…/TIGER_2018_graphm3_curvdiff_rq/`.

- SID sha256 `54d306482a2f8438d39eb827abbe9b1736f4d059a569a9fb6e225e48b8c89e6a`; source snapshot
  `results/stage2_RQ-VAE/_runs/stage2_289b7bbad1dd46cdb70844d82d65f6bc/…/src`.
- Final collision `0.069341`, three-level unique `240/256/256`, max buckets `236/385/113`.
- `audit_loss 0.053142`, `audit_swap_delta 6.358e-05`, head sha `75493d3c…`, checkpoint sha `2724fe61…`.
- Target digest `cc57aabf…`, coverage `0.7913727071`; embedding `c* = [+0.3243, +0.3413, +0.3251, +0.3207]`.
- Layered record (`§63`, written before any Stage3 score):
  `results/research/issue545/stage2_metrics/54d306482a2f8438d39eb827abbe9b1736f4d059a569a9fb6e225e48b8c89e6a.json`;
  `l1_hard_er = 12.29044`, positive hit rates `0.086186 / 0.031850 / 0.016914`, occupancy `240/256/256`.
- Encoding changes vs R2 163: L1 97.16%, L1+L2 99.99%, L1+L2+L3 100% (a different target space).

SID admission is enforced by `stage3_start`; collision `0.0693 < 0.40`. Dispatching Stage3.
