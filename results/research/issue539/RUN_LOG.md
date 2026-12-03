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
