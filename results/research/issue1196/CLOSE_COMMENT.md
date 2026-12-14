## #1196 Balanced Forman bottleneck groups implemented (no training)

- Added Balanced Forman curvature, low-curvature candidate screening, train-only
  held-out next-purchase support, and matched three-group construction.
- Real graph: 2,234 removed edges, 463 behaviour-supported removed edges,
  matched backfill count **456** at constant weight `0.25`.
- Group 1: 113,130 edges; groups 2/3: 113,586 edges each; groups 2/3 weight sums
  both `53,977,642.0`.
- Offline 32-d held-out coordinate recovery (hit@10 / MRR):
  group1 `0.058573 / 0.021873`, group2 `0.057873 / 0.021838`,
  group3 `0.057739 / 0.021829`.
- Tests: **5 passed**; host-group receipt is hash-bound; validation/test were
  never opened.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, replay or rerank.
