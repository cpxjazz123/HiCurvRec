# Issue #913 hardware precheck — FAILED (2026-12-08)

## Gate

Issue #913 step 1 requires `nvidia-smi -L` to list at least 4 usable GPUs; otherwise stop and
record the blocker, with single-GPU downgrade explicitly forbidden.

## Observed (2026-12-08, local +11)

- `nvidia-smi -L` → 1 device only:`GPU 0: NVIDIA A100-SXM4-40GB` (UUID `GPU-5bd8fe1f-…`).
- `/proc/driver/nvidia/gpus/` lists **8** PCI devices (`0000:07:00.0`, `0000:0f:00.0`,
  `0000:47:00.0`, `0000:4e:00.0`, `0000:87:00.0`, `0000:90:00.0`, `0000:b7:00.0`,
  `0000:bd:00.0`) — the host has 8 A100s but only 1 is exposed to userspace.
- `CUDA_VISIBLE_DEVICES` unset.
- `dmesg` latest NVRM: repeated `Xid 13` (Graphics SM Warp/Global Exception, Out Of Range
  Address, multiple SM/GPC) on PCI `0000:0f:00`, followed by `Xid 43`
  (GPU stopped processing, pid python). No later recovery record.
- GPU 0 is idle (0 MiB, 0 % util); no training process running.

## Decision

- C1 FAILED → per the Issue text, **STOP**. No Stage2, SID export, Stage3 or Stage4 was started.
- No single-card run was attempted (unlike #909, this Issue forbids it).
- Issue stays **OPEN** until the host exposes ≥4 GPUs (driver reset / node maintenance);
  then execute the frozen four-card checklist in `CONTRACT.md`.

## Reference

#909 single-card result (1,770 / 24,772, R@10 0.071452) is recorded in
`results/research/issue909/` and remains marked non-comparable to four-card references.

## Re-check 2026-12-08T15:08+11:00 (after 1 h watch)

- `nvidia-smi -L`: still 1 device (`GPU 0`); count = 1.
- `dmesg` unchanged: last NVRM records remain `Xid 13` / `Xid 43` on `0000:0f:00`; no new recovery/reset events.
- Decision unchanged: #913 stays OPEN; no training dispatched; watcher restarted for host recovery to ≥4 GPUs.

## Re-check 2026-12-08T16:09+11:00 (after second 1 h watch)

- `nvidia-smi -L`: still 1 device; count = 1.
- `dmesg`: unchanged `Xid 13` / `Xid 43` on `0000:0f:00`; no reset/recovery events.
- Two consecutive recovery windows (13:15→16:09) produced no change. Host-level GPU recovery
  (driver reset / node maintenance) is required; no further auto-watch is scheduled.
  #913 remains OPEN with zero training dispatched.
