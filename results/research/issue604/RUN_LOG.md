# Issue #604 run log

## Implementation
- Candidate `stage2_RQ-VAE/TIGER_2018_graphwedge_orthogeospec_rq`, copied from
  `TIGER_2018_graphwedge_riccisigned_v3_rq`; `model/layers.py` and `model/model.py`
  keep the frozen Euclidean RQ-VAE.
- New `orthogeospec.py`: orthogonal-complement manifold residual and parameter-free
  gate from `kappa = max|c*|` and `eta_orth`.
- Trainer keeps the full spec head and adds a second head on the same live STE
  `quantized`; loss is `w_epoch * (Huber_spec + lambda_man * Huber_orth)`.
- Target identity: `kappa=0.66094804`, `eta_orth=0.75083705`,
  `lambda_man=0.49626428`, `orth_max_corr=6.78e-17`, 32 active columns.

## Stage2
- Run `stage2_2c7602dcb6f94debb2a253a09f8f02f1`: collision `0.038097`,
  raw unique `9,544`, occupancy L1/L2/L3 `246/255/256`.
- SID quality passed (warnings: quant_error 0.143, effective_rank 12.32).
- `audit_loss_spec=0.225893`, `audit_loss_orth=0.256256`,
  `audit_swap_delta=3.74e-05`.

## Gate A Stage3 / Stage4 / R2
- `2,611 / 24,772` hits, `R@10=0.105401`, gate A `2,481` PASS.
- Stage4 `audit_20261204T034112Z.json`: PASS, archive_ready.
- R2 `r2:genrec/301/`.

## Gate B Stage2 / Stage3 / Stage4 / R2
- Stage2 collision `0.065813`, SID gate pass.
- Stage3 `2,348 / 24,772` hits, `R@10=0.094784`, gate B `2,468` FAIL.
- Stage4 `audit_20261204T035601Z.json`: PASS, archive_ready.
- R2 `r2:genrec/303/`.
