# Issue #542 run log — GyroComposeRQ

## Mode
`FROZEN`: only the composition of the three level codes changes; the encoder, RQLayer
(incl. L3 Sinkhorn), decoder and rigid linear head stay Euclidean.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_gyrocompose_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. PROVENANCE `changed_vs_baseline` =
`model/layers.py`, `model/model.py`, `scripts/ddp_smoke.py`, `train_rqvae.py`;
`model/layers.py` only gains the optional `return_levels` keyword.

## Mechanism
`q_euc = q1+q2+q3`; per-sample 4-block RMS `s`; per block
`exp_c(q_l/s)`, ordered Möbius `a1 ⊕ a2 ⊕ a3`, `log_c`, exact norm projection to
`||q_gyro|| == ||q_euc||`. `c=0`/cold is `q_euc` bitwise (cold) or to 1e-5 (c=0).
`CurvBank.alpha` is the only new group (`5·LR`); `saved_curvatures`/`curvature_bank`
persist in the checkpoint.

## Tests
- `python3.9 -m pytest tests -q` -> 49 passed.
- Four-rank gloo smoke: `ENC_MOVED=True DEC_MOVED=True HEAD_MOVED=True CURV_MOVED=True
  DDP_OK world=4 loss=1.62972105 head_diff=0 curv_diff=0 energy_ratio=1.00000000
  denom_min=0.997829 nc=0.001863`.

## Dispatch
Pending `stage2_start`.
