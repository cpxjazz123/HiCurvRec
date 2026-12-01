Completed. Both production paths now run four-card DDP with 1024 per rank, accumulation 1, global batch 4096.

- Stage2: `BATCH_SIZE_PER_RANK=1024`; one optimizer step per local batch; `train_start` logs `local_batch_size=1024`, `gradient_accumulation_steps=1`, `global_batch_size=4096`. Corrected run `stage2_397339a04d674235a5abc8bdffe3caaa`: collision 0.037089, occupancy 250/256/256, SID sha `6b1509f4…`.
- Stage3: `BATCH_SIZE=1024`; generation `Dec-01-2026_15-53-24` logs `launch_mode=ddp4`, `batch_size=1024`, `global_train_batch=4096`, 150 epochs, R@10 **0.10293880187308252** (base 0.084491, beh 0.103585, hop2diff 0.079525); `decode_trace` rank_mismatches 0; R2 archive **163**.
- Smoke evidence: `results/research/issue378/ddp_smoke_batch4096.log` (`global_batch_size=4096`). Earlier batch-16384 runs are recorded as superseded diagnostics.
- Evidence: `results/research/issue380/RUN_LOG.md`, `results/research/issue378/RUN_LOG.md`, `VERDICT.md`.
