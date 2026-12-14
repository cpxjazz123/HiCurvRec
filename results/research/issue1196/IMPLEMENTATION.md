# Issue #1196 corrected implementation (issue #1199)

## Split and construction

- `temporal_splits` uses the frozen per-user row order.  For users with at
  least two training rows, the penultimate row supplies edge-selection support
  and the final row supplies offline recovery pairs.  Validation and test files
  are never opened.
- `construction_graph` builds the graph only from rows before each user's last
  two rows.  The construction graph therefore contains no row from the support
  or evaluation slices.
- Any evaluation transition whose undirected edge is already present in the
  construction graph is removed from the offline evaluation, so offline
  recovery has no direct graph edge.  The counts are recorded in
  `groups_stats.json`.
- The builder rejects a frame without the `user` column; per-user row order is
  preserved rather than sorting by history length.

## Matched groups

- Base graph: 68,920 hard edges; filtered edges: 5,645; low-curvature candidates:
  1,414.
- Positive-support low-curvature candidates: `k = 5`; groups 2 and 3 each
  backfill exactly those 5 edges with uniform weight `1.0`.
- Group 1: 68,920 edges; groups 2/3: 68,925 edges each.  Group 2/3 have equal
  edge count and weight distribution.
- Offline recovery on the graph-absent evaluation slice:
  group 1 `17,887` pairs / R@10 `0.0086655`;
  group 2 `17,900` / `0.0088268`;
  group 3 `17,887` / `0.0086655`.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
