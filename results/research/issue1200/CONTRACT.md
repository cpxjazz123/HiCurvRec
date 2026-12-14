# Issue #1200 contract (Stage-2 only; no training)

## Scope

`INFRA_MODE=FROZEN`: only the issue #1196 mechanism, its tests, and issue
evidence may change.  No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.

## Mechanism

Balanced Forman curvature for an undirected edge `(u,v)`:

```
p = min(du,dv), q = max(du,dv)
s1 = |N(u) ∩ N(v)|                 # triangle count
s2 = number of simple 4-cycles containing (u,v)
F(u,v) = 2/du + 2/dv - 2 + (2/q)*(s1+s2-1) + (1/p)*s1
```

`min(du,dv) <= 1` maps to `0.0`.  A C4 edge is exactly `0`, a triangle edge
`0.5`, and a bridge `-4/3` in the truth fixtures.

## Split and construction

- Construction graph reads only `train.parquet` rows before each user's last
  two rows.
- Support is the penultimate row; recovery is the final row.  Support and
  recovery use the frozen per-user order with history length primary and row
  index as the deterministic tie-breaker.
- Every evaluation undirected key is removed from the construction graph.
  Support/evaluation key sets are asserted disjoint; no validation or test
  file is read.
- Groups 2 and 3 backfill exactly the same number of **positive-support**
  filtered edges with uniform weight `1.0`; zero-support edges never qualify.

## Falsifiable predictions

1. Candidate and reference curvature agree exactly on the small truth graphs.
2. No evaluation key can be found in the construction graph.
3. Group 2/3 sparse matrices contain exactly the declared backfill edges at
   weight `1.0` and have equal edge counts.
4. Full candidate tests and host-free candidate tests pass with the frozen
   `model/*.py` and codebooks unchanged.
