# Issue #1177 report: v63 CLCS implementation (Stage-2 only, no training)

## Implemented

- `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq` copied from the frozen
  Phase-1 recip tree, with `ARM_NAME` and result directory changed.
- `v63_operator.py`: `F_orth`, normalized Laplacian, Chebyshev heat, certified
  `lam_upper=2.0`, zero flow, cell permutation and cell-locked SID.
- `v63_target.py`: hash-bound `T0/T_kappa/T63` target container.
- `v63_export.py`: frozen L1/L2, cell-locked suffix, G1 gate, four-code
  uniqueness, manifest and explicit plain-`get_indices` rejection.
- `v63_wiring.py`: frozen Phase-1 prefix + trainable L3 path.
- `train_rqvae.py`: loads the v63 target and calls `build_item_sids` at export.
- `model/*.py`: 4/4 byte-identical to Phase-1.

## Verification

- Full candidate suite: **85 passed**, exit 0 (112.81s).
- Target preflight: 1,580 `T_kappa` rows / 72 `T63` rows / rel norm
  0.06066315648260001 / 1,575 cells.
- G1: 0/9,922 mismatches on both prefix columns; 9,922 unique four-code rows.
- No Stage2/SID/Stage3/Stage4 training, evaluation, tuning, or postprocess.
