# Issue #1201 contract (Stage-2 only; no training)

- The main builder must exclude the union of support and evaluation undirected keys
  from the construction graph.
- It must fail closed if either intersection is non-empty:
  `len(set(support) & construction_edges) == 0` and
  `len(set(evaluation) & construction_edges) == 0`.
- Rebuild all three #1196 groups and update target/graph SHA-256 values.
- No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
- `model/*.py` remains 4/4 byte-identical; codebooks remain 256/256/256.
