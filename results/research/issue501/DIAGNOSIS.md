# Issue #501 diagnosis

## Observation

Every motif target tested so far beats `base_rq` but none reaches R2 163:

| candidate | motif | coverage | real edges | R@10 | vs base_rq |
|---|---|---:|---|---:|---:|
| `graphm3` | undirected triangle | 79.14% | yes | 0.099629 | +375 |
| `graphm4` | 4-ring (virtual chords) | 98.32% | no | 0.093089 | +213 |
| `graphffl` | directed FFL | 74.90% | yes | 0.093008 | +211 |
| `graphrecip` | reciprocal dyad | 20.68% | yes | 0.086065 | +39 |

Two explanations remain entangled: closure strength and coverage. The only
high-coverage motif (`graphm4`) buys its coverage with non-adjacent virtual
edges, so no experiment has yet isolated "real edges at near-full coverage".

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H36 | Real-edge open wedges at 99.9% coverage beat the closed triangle. | untested | UNTESTED |
| H37 | Coverage helps but closure still dominates: wedge sits between m4 and m3. | #495 vs #488 ordering | UNTESTED |
| H38 | An open (non-closed) structure carries no usable global signal; wedge ≈ m4 or below. | graphrecip sparsity | UNTESTED |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json` (triangle 0.099629),
  `results/research/issue495/stage3_analysis.json` (4-ring 0.093089),
  `results/research/issue498/stage3_analysis.json` (FFL 0.093008),
  `results/research/issue500/stage3_analysis.json` (reciprocal 0.086065).
- `results/research/issue501/graphwedge_stats.json`: 115,364 real edges all
  positive, 9,913 valid / 9 masked, coverage 99.91%.

## Six pre-training answers

1. **Specific problem**: can a real-edge-only motif reach near-full coverage and
   convert that coverage into Recall without the closure signal?
2. **Evidence**: m3 (closed, 79%) > m4 (open/virtual, 98%) > ffl (74.9%) >
   reciprocal (20.7%); coverage and closure are confounded so far.
3. **Mechanism action**: weight every real edge by its number of non-closed
   two-hop paths; cliques vanish; triangle-free regular graphs give uniform
   weight; distilled through the unchanged baseline readout.
4. **Substantive difference**: same readout/ramp/rank and same hash-bound target
   protocol; only the graph semantics change (induced P3 vs closed triangle,
   4-ring, FFL, reciprocal).
5. **Falsifiable prediction**: if the wedge score lands above 0.099629 the
   coverage explanation wins; between 0.093089 and 0.099629 closure still
   dominates; at or below 0.093089 the open structure is not informative.
6. **What would refute the mechanism**: a wedge score statistically
   indistinguishable from `graphm4` while its coverage is identical would show
   the extra real-edge information is inert; the single frozen run decides.
