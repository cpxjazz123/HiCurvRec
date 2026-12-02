# Issue #498 diagnosis

## Observation

The undirected triangle motif (#488) is the best graph target so far:

| candidate | motif | coverage | R@10 | vs base_rq | vs R2 163 |
|---|---|---:|---:|---:|---:|
| `graphm3` | undirected `A_△` | 79.14% | 0.099629 | +375 | −82 |
| `graphm4` | 4-ring `A_□` | 98.32% | 0.093089 | +213 | −244 |
| `graphm34` | fused | 98.38% | 0.093896 | +233 | −224 |

`graphm3` still ignores the direction of the transitions; a directed FFL keeps
only temporally consistent closure.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H31 | Directed FFL closure is a better inductive bias than undirected closure. | untested | UNTESTED |
| H32 | The FFL filter is too sparse (75.1% coverage) to beat `graphm3`. | `graphffl_stats.json` masked 2,490 | UNTESTED |
| H33 | Any motif target beyond the undirected triangle loses to plain diffusion. | #488/#495/#496 ordering | INCONCLUSIVE |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json`: triangle target is +375 vs
  `base_rq`, −82 vs R2 163.
- `results/research/issue495/stage3_analysis.json` and
  `results/research/issue496/stage3_analysis.json`: non-closed motifs (4-ring,
  fusion) land lower.
- `assets/behavior_graph_2018/forward.npz` sha256 `775f99b7…`: 118,942 directed
  edges.

## Six pre-training answers

1. **Specific problem**: does direction-aware closure beat undirected closure?
2. **Evidence**: `graphm3` is the strongest target but direction-blind; the
   directed graph is available and hash-frozen.
3. **Mechanism action**: only edges participating in a transitive triangle
   survive, and their weight counts all three roles (`B²`, `BBᵀ`, `BᵀB`).
4. **Substantive difference**: same readout/ramp/rank as the previous motif
   targets; only the graph semantics (directed FFL vs undirected triangle) change.
5. **Resolution metric**: `test_R@10` paired against `base_rq`, `graphm3`,
   R2 163 and R2 123 plus the layered decomposition.
6. **Knowledge if negative**: separates "direction matters" from "the FFL filter
   is just sparser".
