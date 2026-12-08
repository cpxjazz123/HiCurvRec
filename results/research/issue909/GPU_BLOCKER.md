# Issue #909 GPU blocker — 4-card DDP impossible on this host (2026-12-08 13:00 +11)

## Requirement

#909 authorises one full Stage2 run with 4-GPU single-node DDP (`world_size=4`, per-rank 1024,
gradient accumulation 1, global batch 4096).  Single-card formal training is forbidden
(CLAUDE.md §19d0: "禁止为了并发把候选钉在单卡上改变全局 batch"), so the protocol cannot be
satisfied with fewer than four visible devices.

## Observed state

- `nvidia-smi -L` → only `GPU 0: NVIDIA A100-SXM4-40GB` (count = 1); GPUs 1–7 not enumerable.
- `/proc/driver/nvidia/gpus/` still lists 8 PCI devices (`0000:07:00.0`, `0000:0f:00.0`,
  `0000:47:00.0`, `0000:4e:00.0`, `0000:87:00.0`, `0000:90:00.0`, `0000:b7:00.0`, `0000:bd:00.0`),
  so the host has 8 A100s but the driver exposes only one to userspace.
- `CUDA_VISIBLE_DEVICES` unset.
- `dmesg` (latest NVRM entries): repeated `Xid 13` (Graphics SM Warp/Global Exception,
  `Out Of Range Address`, multiple SM/GPC on PCI `0000:0f:00`), followed by
  `Xid 43, pid=1308137, name=python, channel 0x0000000a` ("GPU stopped processing").
- `stage2_start` probe on `TIGER_2018_graphm4_geokernel_v28_rq` returned
  `visible_count=1`, `required=4`, `mode="single-gpu"` and created dispatch
  `stage2_ed53ebd339e649f08bdcaae65561dda7` in single-GPU fallback.  That dispatch was
  terminated before any run workspace/result directory existed; **no training, SID export,
  Stage3 or Stage4 was started** (`results/stage2_RQ-VAE/_runs/stage2_ed53…` does not exist,
  no `train_rqvae`/`torchrun` process remains).

## Decision

- Formal Stage2/Stage3 for #909 cannot run while the host exposes 1 of 8 GPUs.
- Do **not** start a single-card formal run; the issue stays **OPEN** until the host recovers
  4 GPUs (driver reset / node maintenance) and a 4-card dispatch can be made.
- Observed infrastructure gate hole (not fixed in this issue, no authorization): the Stage2
  dispatcher fell back to `mode="single-gpu"` instead of refusing when
  `visible_count < required`; the formal candidate should be rejected, not downgraded.

## Evidence

- `nvidia-smi -L`, `/proc/driver/nvidia/gpus/*`, `dmesg` Xid 13/43 excerpts (recorded above).
- `stage2_start` probe output (gpu_probe.mode=single-gpu, visible_count=1, required=4).
- No `results/stage2_RQ-VAE/_runs/<dispatch>` directory and no training processes.
