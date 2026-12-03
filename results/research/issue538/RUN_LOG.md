# Issue #538 run log — GyroIsoEncRQ

## Mode
`FROZEN`: only the final encoder projection changes; `RQLayer`, decoder, linear head,
full-code Huber and SID protocol stay as in #488.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_gyroisoenc_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. PROVENANCE `changed_vs_baseline` =
`model/model.py`, `scripts/ddp_smoke.py`, `train_rqvae.py`; `model/layers.py` and the
decoder are byte-identical.

## Mechanism
`encoder.mlp[-1]` is an energy-preserving `GyroIsoLinear(128→32)`:
per-sample 4-block RMS normalisation `s_i`, curved output `u_curv`, exact rescaling
`z = b + (||u_euc||/||u_curv||) u_curv`. No tau calibration. `c=0` uses the Taylor
branch (allclose linear, alpha gradient alive); `cold_curvature=True` is bitwise
`F.linear`; `saved_curvatures`/`curvature_bank` persist for the frozen export path.

## Tests
- `python3.9 -m pytest tests -q` -> 47 passed.
- Four-rank gloo smoke:
  `ENC_MOVED=True CURV_MOVED=True DDP_OK world=4 loss=1.62972105
  head_diff=0 curv_diff=0 energy_ratio=1.00000000`.

## Dispatch
Pending `stage2_start`.
