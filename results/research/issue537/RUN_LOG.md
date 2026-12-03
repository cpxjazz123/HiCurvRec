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

## Stage2 (valid formal run)
- `stage2_13f43a2211474d9faaa2ee1f87dbd60a`, exit 0, four ranks, 1000 epochs.
- collision 0.082342; l1/l2/l3 unique 232/255/256; max buckets 179/346/108.
- curvatures -0.2470 / -0.2018 / -0.2281 / -0.2484; tau 0.2521 / 0.2544 / 0.2792 / 0.2348.
- audit_loss 0.045028, swap delta 6.40e-05; SID sha `554204702397c3eb...`,
  export manifest rewritten from the checkpoint (`differing_items=0`, 61 rotated items).
- layered record: `l1_hard_er = 14.0782`, positive hit rate 0.1147, negative 0.00842,
  enrichment 3.035 bits. SID gate: collision 0.0828, quant_error 0.0926, rank 4.06.

## Stage3
- Generation `Dec-03-2026_12-33-46`: `test_R@10 = 0.09591474245115453` (2,376 hits),
  `test_R@5 = 0.07742612627`.
- Paired: graphm3 -92, gyrocurv2 -4, r2_163 -174, r2_123 -190.
- First failures L1/L2/L3/4th = 12,487 / 7,963 / 974 / 972; L2|L1 0.3518, L3|L2 0.7746.

## Stage4
- PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T014400Z.json`).

## Archive
- `r2:genrec/236/`, 49 files, exit 0 (235 was taken concurrently by another upload);
  ledger 251 entries.
