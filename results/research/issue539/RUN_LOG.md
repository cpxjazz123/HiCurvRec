# Issue #539 run log — DualGyroIsoRQ

## Mode
`FROZEN`: only the two latent projections change; `RQLayer`, the Euclidean MLP
interiors, the rigid linear head and the full-code Huber stay as in #488.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_dualgyroiso_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. PROVENANCE `changed_vs_baseline` =
`model/model.py`, `scripts/ddp_smoke.py`, `train_rqvae.py`; `model/layers.py` is
byte-identical.

## Mechanism
`encoder.mlp[-1] = GyroIsoLinear(128→32, 4×32)` with `c_enc`;
`decoder.first = GyroIsoLinear(32→128, 4×8)` with an independent `c_dec`.
Both ends normalise by per-sample 4-block RMS and rescale exactly to the Euclidean
output norm. `CurvBank(alpha_enc, alpha_dec)` is one optimiser group at `5·LR`;
`saved_curvatures` at both ends and `curvature_bank` persist for the frozen export path.

## Tests
- `python3.9 -m pytest tests -q` -> 47 passed (threads pinned to 1 in the dual test).
- Four-rank gloo smoke: `ENC_MOVED=True DEC_MOVED=True CURV_ENC_MOVED=True
  CURV_DEC_MOVED=True DDP_OK world=4 loss=1.62972105 head_diff=0 enc_diff=0
  dec_diff=0 energy_enc=1.00000000 energy_dec=1.00000000`.

## Dispatch
Pending `stage2_start`.

## Stage2 (single formal run)
- `stage2_55321b1e67904a9db7752f2019ea794a`, exit 0, four ranks, 1000 epochs.
- collision 0.076295; l1/l2/l3 unique 238/256/256; max buckets 219/329/127.
- `c_enc = [0.0132, -0.0147, -0.0365, -0.0315]` (still collapsed);
  `c_dec = [0.1102, -0.0998, -0.0559, 0.0091]` (decoder group alive).
- geometry: encoder/decoder radius rms 1.0, energy ratios 1.0; decoder part_norm_max 1.578.
- audit_loss 0.044817, swap delta 6.35e-05; export `differing_items=0` (49 rotated);
  rank diffs 0. SID sha `05f308511734eae1...`; layered record `l1_hard_er = 12.0283`.
- SID gate: collision 0.0763, quant_error 0.0598, effective rank 4.14.

## Stage3
- Generation `Dec-03-2026_14-07-43`: `test_R@10 = 0.09345228483772` (2,315 hits),
  `test_R@5 = 0.07573066365`.
- Paired: graphm3 -153, #538 -68, gyrocurv2 -3, r2_163 -235, r2_123 -251.
- First failures L1/L2/L3/4th = 11,828 / 8,828 / 1,056 / 745; L2|L1 0.3180,
  L3|L2 0.7434.

## Stage4
- PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T031847Z.json`).

## Archive
- `r2:genrec/239/`, 49 files, exit 0; ledger 254 entries.
