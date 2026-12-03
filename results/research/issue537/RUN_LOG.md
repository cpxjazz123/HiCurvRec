# Issue #537 run log — GyroEncRQ

## Mode
`FROZEN`: only the final encoder projection changes; `RQLayer`, decoder, linear head,
full-code Huber and SID protocol stay as in #488.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_gyroenc_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. PROVENANCE `changed_vs_baseline` =
`model/model.py`, `scripts/ddp_smoke.py`, `train_rqvae.py`; `model/layers.py` and the
decoder are byte-identical.

## Mechanism
`encoder = prefix(768→512→256→128, ReLU) + GyroLinear(128→32, 4×32)`;
`tau` calibrated once at the end of epoch 500 and frozen; `bank.alpha` trained at
`5·LR`; training, evaluation, audit and `get_indices` export share the same
`curvatures`/`cold_curvature=False` path after epoch 500.

## Tests
- `python3.9 -m pytest tests -q` -> 48 passed.
- Four-rank gloo smoke:
  `ENC_MOVED=True CURV_MOVED=True DDP_OK world=4 loss=1.62972105
  head_diff=0 curv_diff=0 tau_diff=0`.

## Dispatch
Pending `stage2_start`.

## Defect found at the Stage3 gate (run 1 invalidated)
- `stage2_b5b4bdb07c024b0e8e7d2f5221b969a1` trained and exported from the live
  module, but the frozen `export_check` re-exported from the checkpoint with no
  explicit curvatures, so its `item_sids.json` (8,955 distinct triples, collision
  0.0975) did not match the trainer table (9,160 triples, 0.0768); `sid_quality`
  additionally could not read `encoder.mlp`.
- Fix: the encoder is registered as `encoder.mlp` with the Gyro tail as its last
  layer; the tail carries a `saved_curvatures` buffer bound at the end of training;
  `get_indices` without an explicit curvature uses that buffer, so the frozen
  export path reproduces the warm SID. The checkpoint also stores
  `curvature_bank`. Tests 49 passed, smoke unchanged.
