# Issue #411 - scheduling state and evidence binding

- `stage2_worker_main` now waits for its child and for `train_end` + required artifacts, then writes
  `completion_receipt.json` into the run result directory and records `completed`/`failed`,
  exit code, source digest, logs, metric row count, last epoch, world size, per-rank batch and
  global batch in the state.
- `stage2_status` returns `smoke_pending` while the worker exists but the immutable workspace is
  not yet created, instead of a missing-workspace refusal.
- Terminal state set includes `completed` and `failed`.
- Verified run `stage2_96d311dfc9df41fab80ae8a6fa634b9e`:
  status `completed`, evidence `train_end`, world_size 4, batch/rank 1024, global 4096,
  metrics rows 1004, last epoch 1000, receipt at the run result.
- A second `stage2_start` while that run was live was refused:
  `a stage2 process for this tree is already live`.
- No Stage3/analysis experiment: issue requests scheduler/evidence repair only.
