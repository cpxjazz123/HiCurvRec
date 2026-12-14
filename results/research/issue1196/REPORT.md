# Issue #1196 report: Balanced Forman bottleneck backfill (Stage-2 only, no training)

## Pipeline

- `balanced_forman_curvature` computes the original-graph Balanced Forman curvature before motif filtering:
  `F(u,v)=2/du+2/dv-2 + 2*T(u,v)/max(du,dv) + S(u,v)/max(du,dv)`.
- `temporal_splits` uses two disjoint train-only rows per user: the penultimate
  training row supplies edge-selection support, the final row supplies offline
  recovery pairs. No validation/test data is read.
- Backfill candidates require `support > 0`; zero-support filtered edges are
  never selected.
- Group 1 is the #1195 4-cycle graph. Group 2 backfills the highest-support
  filtered edges. Group 3 backfills the highest-support low-curvature edges.
  Both use uniform weight 1 and identical edge count.

## Host results (offline, disjoint train-only split)

- base edges 113,130; filtered 2,234; low-curvature 565; support pairs 22,714;
  evaluation pairs 22,630; k=107 (positive-support low-curvature candidates).
- group 2/3 both have 113,237 edges, 107 uniform backfill edges; exact count and
  weight-distribution match.
- group 1/2/3 target SHAs: `d0f3bb62...`, `2ade777e...`, `20a3c6cc...`.
- offline recovery (pairs 22,489 / 22,524 / 22,493):
  R@10 `0.02708 / 0.02726 / 0.02716`; mean rank `4.993 / 5.067 / 5.036`.
  These are offline diagnostics, not Stage3 metrics.

## Verification

- `python3.9 -m pytest tests -q`: **44 passed in 7.53s**
- no-host: **42 passed, 2 skipped in 7.23s**
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
