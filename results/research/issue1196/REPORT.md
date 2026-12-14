# Issue #1196 report: Balanced Forman bottleneck backfill (Stage-2 only, no training)

## Pipeline

- `balanced_fallback.balanced_forman_curvature` computes, on the **original**
  behavior graph before motif filtering,
  `F(u,v)=2/du+2/dv-2 + 2*T(u,v)/max(du,dv) + S(u,v)/max(du,dv)`,
  where `T` is the triangle count and `S` the simple 4-cycle count.
- The low-curvature candidate set is the lower quartile of filtered-edge
  curvature (229 edges selected for the host run are in the low set).
- `heldout_support` uses only the final row per user in
  `results/stage0_build_parquet_2018/train.parquet`; it never reads validation
  or test data.
- Group 1 is the #1195 4-cycle participation graph. Group 2 backfills the
  256 highest-training-support filtered edges. Group 3 backfills the 256
  highest-support edges among low-curvature candidates. Both backfill sets use
  uniform weight 1, so edge count and weight distribution are exactly matched.

## Host results (offline, held-out training next-purchase)

- base edges 113,130; filtered 2,234; low-curvature 565; backfill k=256.
- group 2 and group 3 both have 113,386 edges and exactly 256 uniform backfill
  edges (`same_backfill_count=true`, `same_weight_distribution=true`).
- group 1 target digest `a415a38b...`; group 2 `1c41719b...`; group 3 `95698e86...`.
- offline coordinate 1-NN recovery over 22,499 held-out pairs:
  group 1 R@10 0.02708, group 2 0.02640, group 3 0.02636; mean rank
  4.993 / 5.158 / 4.968. These are offline diagnostics, not Stage3 metrics.

## Verification

- `python3.9 -m pytest tests -q`: **44 passed in 7.24s**
- Tests cover bridge negative curvature vs dense K4 positive curvature,
  low-curvature selection, train-only held-out support, exact group matching,
  symmetry, and host target hashes.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
