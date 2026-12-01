# Issue #380 — frozen global batch 4096 on four ranks

## Acceptance

- Stage2 four-card production path: 1024 per rank, accumulation 1, global 4096.
- Stage3 four-card production path: 1024 per rank, global 4096.
- Logs confirm local batch, accumulation and effective global batch.
- Keep optimizer/scheduler/SID/evaluation contracts otherwise unchanged.

## Changes

- `stage2_RQ-VAE/TIGER_2018_graphcoord_rq/train_rqvae.py`: `BATCH_SIZE_PER_RANK = 1024`; one optimizer step
  per local batch; head gradients averaged per step; scheduler still steps once per epoch. `train_start`
  records `local_batch_size=1024`, `gradient_accumulation_steps=1`, `global_batch_size=4096`.
- `stage3_T5Train/train_HG-Rec.py`: `BATCH_SIZE = 1024`; `train_start` already computes
  `global_train_batch = batch_size * world_size = 4096`.
- Single-card diagnostic path remains 1024 (one card), recorded separately.

## Evidence

- four-rank smoke: `results/research/issue378/ddp_smoke_batch4096.log`; `train_start` global 4096.
- corrected Stage2 run `stage2_397339a04d674235a5abc8bdffe3caaa`: `train_start` global 4096, collision
  0.036686, occupancy 250/256/256, SID sha `6b1509f4…`.
- corrected Stage3: pending completion; `train_start` must report `launch_mode=ddp4`, batch 1024,
  global_train_batch 4096.
