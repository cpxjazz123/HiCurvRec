# Issue #1153 check 1 - execution trace

## Stage2

- command: `mcp__stage2_start TIGER_2018_graphrecip_v60_shape_rq`
- first dispatch `stage2_69cf...` failed before epoch 1: `NameError: BEHAVIOR_WEIGHT_MAX` in `train_start` record.
- metadata-only fix: `shape_weight_max=SHAPE_WEIGHT_MAX` / `shape_ramp_start_epoch=RAMP_START_EPOCH`
  (commit `bdd0299653`; no mechanism math touched).
- second dispatch `stage2_87a13b832eca4cce953802efa8f08898`
  - log: `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/logs/train_run.log`
  - native log: `results/stage2_RQ-VAE/_runs/stage2_87a13b832eca4cce953802efa8f08898/TIGER_2018_graphrecip_v60_shape_rq/result/logs/train_migrated.log`
  - completion: exit 0, 1000 epochs, 149.5 s, `completion_receipt.json`
- archive binding created with `tools.stage2_runtime.archive_audit.create_binding`.
- layer record: `results/stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/stage2_metrics/dc17d011...json`.

## Stage3

- command: `mcp__stage3_start --item-sids <final item_sids.json>`
- the runtime reported an already-live process (the existing single-card
  `.stage3` harness); its SID, variant, protocol and archive binding all match this
  run, so it is the run under observation.
- env: `GENREC_COUNT_ONLY=1`, deterministic bootstrap, single GPU.
- output root: `results/stage3_T5Train/TIGER_2018_graphrecip_v60_shape_rq/`
- result: `STAGE3_RESULT.json`; L1 10,791, full 1,982; INVALID_L1_PREFIX_FREEZE.

## Hashes

See `STAGE2_EXPORT.json`; final SID `dc17d011...`, trainer SID `cadd88de...`,
checkpoint `8ab810a6...`, binding `0bd95d56...`.
