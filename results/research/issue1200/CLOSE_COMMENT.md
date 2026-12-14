Issue #1200 completed (Stage-2 only, no training).

- Balanced Forman formula now exactly matches the reference; C4=0, triangle=0.5, bridge=-4/3.
- Construction is built only from train rows before each user's last two rows; all 21,671 evaluation keys are excluded and asserted absent.
- Support/recovery are disjoint train-only slices; history length plus frozen row index is deterministic.
- Positive-support low-curvature backfill: k=9; groups 2/3 both 67,134 edges with uniform weight 1.0.
- Full candidate 51 passed / 7.61s; reference 6 passed / 1.42s; no-host 48 passed / 3 skipped / 8.38s.
- #1196/#1197/#1199 receipts refreshed; #1197 duration is 8.93s.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.

Evidence: `results/research/issue1200/`.
