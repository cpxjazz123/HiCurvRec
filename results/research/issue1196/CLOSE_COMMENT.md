Issue #1196 mechanism audit fixes completed without training.

- Support selection now uses the penultimate train row per user; offline recovery uses the disjoint final row (train only, no val/test).
- Zero-support filtered edges are excluded; host k=107 positive-support low-curvature backfill edges, exactly matched in count and uniform weight between groups 2/3.
- Group 3 target SHA-256 `20a3c6cc...`, digest `0c309b70...`.
- Offline recovery (22,489/22,524/22,493 pairs): R@10 `0.02708/0.02726/0.02716`, mean rank `4.993/5.067/5.036` (not Stage3).
- Tests: **44 passed in 7.53s**; no-host **42 passed, 2 skipped in 7.23s**, including non-empty backfill and zero-support rejection.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
