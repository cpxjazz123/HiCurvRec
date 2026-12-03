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

## Stage2 (single formal run)
- `stage2_7e6956ea75c9423f8fb15842b81ab9cf`, exit 0, four ranks, 1000 epochs.
- collision 0.077303; l1/l2/l3 unique 232/256/256; max buckets 219/310/104.
- `c = [+0.0542, +0.0463, +0.0668, +0.0136]` (positive, small).
- energy ratio 1.0; denominator min 0.9398; non-commutative deviation mean 0.01645,
  max 0.1065; normalized radius mean 0.9858, max 1.5884.
- audit_loss 0.044783, swap delta 6.41e-05; export `differing_items=0` (58 rotated);
  rank diffs 0. SID sha `dfaeb762864ee895...`; layered record `l1_hard_er = 12.7126`.
- SID gate: collision 0.0769, quant_error 0.0599, effective rank 4.14.

## Stage3
- Generation `Dec-03-2026_14-55-14`: `test_R@10 = 0.09333118036492814` (2,312 hits),
  `test_R@5 = 0.07548845471`.
- Paired: graphm3 -156, #538 -71, #539 -3, gyrocurv2 -68, r2_163 -238, r2_123 -254.
- First failures L1/L2/L3/4th = 11,920 / 8,581 / 1,185 / 774; L2|L1 0.3323,
  L3|L2 0.7225.

## Stage4
- PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T040739Z.json`).

## Archive
- `r2:genrec/240/`, 49 files, exit 0; ledger 255 entries.
