# Issue #500 diagnosis

## Observation

Every motif target tested so far beats `base_rq` but none reaches R2 163:

| candidate | motif | coverage | R@10 | vs base_rq |
|---|---|---:|---:|---:|
| `graphm3` | undirected triangle | 79.14% | 0.099629 | +375 |
| `graphm4` | 4-ring | 98.32% | 0.093089 | +213 |
| `graphm34` | fused | 98.38% | 0.093896 | +233 |
| `graphffl` | directed FFL | 74.90% | 0.093008 | +211 |

The reciprocal dyad is the simplest *directed strong* signal not yet tested.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H33 | Reciprocal (reversible) pairs carry a strong behaviour signal and beat `base_rq`. | untested | UNTESTED |
| H34 | The reciprocal motif is too sparse (20.7% coverage) to affect the global SID. | `graphrecip_stats.json` | UNTESTED |
| H35 | Strong single-direction motifs (triangle/FFL) dominate reciprocal pairs. | #488/#498 ordering | INCONCLUSIVE |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json`,
  `results/research/issue498/stage3_analysis.json`: motif ordering.
- `results/research/issue500/graphrecip_stats.json`: 3,578 reciprocal edges,
  2,052 valid / 7,870 masked.

## Six pre-training answers

1. **Specific problem**: is a reversible-pair signal a better basis than a
   closed-nighbourhood one?
2. **Evidence**: the motif series is ordered by closure strength; reciprocity is
   the missing simple case.
3. **Mechanism action**: only bidirectionally observed pairs survive; their
   spectral coordinate is distilled through the unchanged baseline readout.
4. **Substantive difference**: same readout/ramp/rank; only the graph semantics
   change (mutual vs closed).
5. **Resolution metric**: `test_R@10` paired against `base_rq`, `graphm3`,
   `graphffl`, R2 163 and R2 123 plus the layered decomposition.
6. **Knowledge if negative**: separates "mutual edges are a strong signal" from
   "20.7% coverage kills any readout".
