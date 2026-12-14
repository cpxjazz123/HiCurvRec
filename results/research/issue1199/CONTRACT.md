# Issue #1199 contract

## Scope

Stage-2 only; no training, Stage2/3/4, SID export, R2, replay, rerank, or
postprocess.  Model files and codebook sizes must remain unchanged.

## Mechanism

For each user with at least two rows in the frozen `train.parquet` order:

1. `construction_rows = rows[:-2]`
2. `support_transition = last(history)[penultimate row] -> target[penultimate row]`
3. `evaluation_transition = last(history)[final row] -> target[final row]`

The construction graph is the deduplicated undirected graph of all consecutive
history pairs and `last -> target` pairs from `construction_rows`, built with
the frozen behavior-graph rule.

Global invariants:

- `support_keys ∩ evaluation_keys = ∅` after removing evaluation keys present
  in support.
- `evaluation_keys ∩ edge_set(construction_graph) = ∅` for offline recovery.
- Only `support > 0` filtered edges are rankable.
- `k = min(BACKFILL_EDGES, count(behavior), count(low_curvature))`; no padding.
- Groups 2 and 3 have exactly `k` backfill edges, uniform weight `1.0`.

Validation and test files are never opened.
