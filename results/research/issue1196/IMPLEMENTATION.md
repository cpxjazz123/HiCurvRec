# Issue #1196 implementation

## Curvature and groups

- Balanced Forman curvature on the original graph:
  `F(u,v)=2/du+2/dv-2 + (2/max(du,dv))*(s1+s2-1) + (1/min(du,dv))*s1`,
  with `s1` triangles and `s2` unique 4-cycles containing the edge.
- Candidate bottlenecks are original edges with `F<0` and both endpoint
  degrees at least two.
- The hard motif graph is the #1195 4-cycle participation graph.  Only removed
  original edges can be backfilled.
- Held-out behaviour comes only from deterministic rows of `train.parquet`
  (`row % 5 == 0`, last history item -> target); `valid.parquet` and
  `test.parquet` are never opened.
- Group 1: hard graph only.  Group 2: top held-out-supported removed edges.
  Group 3: low-curvature held-out-supported removed edges.  Groups 2 and 3 use
  the same `K` and the same constant backfill weight `0.25`.

## Real artifacts (no training)

- Removed edges: 2,234; supported removed edges: 463.
- Matched backfill count: **456**.
- Group 1: 113,130 edges; group 2/3: 113,586 edges each.
- Group 2/3 weight sums are identical: `53,977,642.0`.
- Offline 32-d held-out coordinate recovery:
  group1 hit@10 `0.058573`, MRR `0.021873`;
  group2 `0.057873` / `0.021838`;
  group3 `0.057739` / `0.021829`.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
