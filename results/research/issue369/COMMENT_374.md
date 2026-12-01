Fixed in `ad0bfd903`.

- Stage3 warm daemons are split per layout: `/dev/shm/genrec-stage3-warm-ddp4.sock` and `...-single-gpu.sock`.
- The ddp4 daemon executes the requested `torchrun` command (four ranks); the single daemon executes the one-process worker.
- Stage2 and Stage3 probe the visible CUDA devices at startup and select the layout from the probe (4+ -> DDP; 1-3 -> single; 0 -> fail closed), with explicit per-mode `CUDA_VISIBLE_DEVICES`.
- Verified: DDP4 generation `Dec-01-2026_14-02-05` reports `reported_mode=ddp4`, `world_size=4`, four GPU processes, `global_train_batch=16384`.
