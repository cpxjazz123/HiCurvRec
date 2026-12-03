# Issue #572 run log — fixed RicciSignedKernelRQ

## Fixes

1. `D_+(u,v)` now sums squared positive-block distances before the square root.
2. `K_sph` uses unit-scale Gaussian exponents and multiplies `beta_plus` only
   outside; `K_hyp` keeps `beta_minus` in the exponent.

Verified in v2 targets: graphm3 `positive_sigma_fine=0.658132313433` equals
`sigma_fine=0.658132313433`; `K_sph` range is now `[1.0000631361, 1.0940654095]`
instead of the old near-constant `[1.0788, 1.0947]`.

## Tests

- wedge v2: `44 passed`; graphm3 v2: `50 passed`.
- Both four-rank DDP smokes pass.

## Gate A — graphwedge v2

- Stage2 `stage2_354a4718b3b048cb9541a3867359d730`, exit `0`.
- SID `54910a348e923235dc7afd5bf38445ba4ee79f815462329ff86a6f77057b4fee`;
  collision `0.0324531344`, gate `allow=true`.
- Stage3 `Dec-04-2026_01-57-13`: hits **`2,573`**, Recall@10
  `0.1038672695`, Recall@5 `0.0836428225`.
- Paired: #501 `+122`, #570 `+10`, #567 `+73`, #565 `+103`, base_rq `+480`,
  R2 163 `+23`, R2 123 `+7`.
- Stage4 `PASS`; R2 `r2:genrec/261/`.

## Gate B — graphm3 v2

- Stage2 `stage2_bad2d03e82ea41cb9b2e2f8753ae2ad0`, exit `0`.
- SID `79d3a41de08ede823183f99b54147b614b2820c36be821eadec96332cacfdf76`;
  collision `0.0714573675`, gate `allow=true`.
- Stage3 `Dec-04-2026_02-15-03`: hits **`2,287`**, Recall@10
  `0.0923219764`, Recall@5 `0.0737526239`.
- Paired: #488 `-181`, #551 `-2`, multi-scale m3 `-74`, base_rq `+194`,
  R2 163 `-263`, R2 123 `-279`.
- Stage4 `PASS`; R2 `r2:genrec/262/`.

No retry, seed, ablation, permutation, or reference retraining was performed.
