# Issue #503 diagnosis

## Observation

The two leading single motifs are separated by 17 hits but disagree on 977 rows:

| candidate | motif | coverage | R@10 | hits |
|---|---|---:|---:|---:|
| `graphm3` | closed triangle | 79.14% | 0.099629 | 2,468 |
| `graphwedge` | induced open wedge | 99.91% | 0.098942 | 2,451 |
| `graphm34` | 0.7 tri + 0.3 4-ring (virtual) | 98.38% | 0.093896 | 2,326 |

`graphm3` and `graphwedge` are topologically orthogonal (closed vs open) and both
live on real edges only; row swaps are 486/503. The failed `graphm34` mix, in
contrast, added non-adjacent virtual chords.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H39 | Equal-weight joint real-edge operator beats both singles. | swap complementarity | UNTESTED |
| H40 | Mixing only dilutes the better single motif; joint between wedge and triangle. | graphm34 degraded | UNTESTED |
| H41 | Equal-weight mixing destroys the triangle signal; joint ≈ graphm34. | graphm34 0.093896 | UNTESTED |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json` (triangle 0.099629),
  `results/research/issue501/stage3_analysis.json` (wedge 0.098942, swaps
  486/503), `results/research/issue496/stage3_analysis.json` (m34 0.093896).
- `results/research/issue503/graphm3w_stats.json`: 73,447 triangle edges,
  115,364 wedge edges, union 115,364 real edges, coverage 99.91%.

## Six pre-training answers

1. **Specific problem**: do the two orthogonal real-edge motif signals add when
   mixed at equal weight, or does mixing dilute?
2. **Evidence**: 17-hit gap + 977-row disagreement; the only previous mix
   (`graphm34`) failed while introducing virtual chords.
3. **Mechanism action**: separate degree normalisation of each motif, equal-weight
   sum, same second-order diffusion and readout.
4. **Substantive difference**: same readout/ramp/rank and hash-bound target
   protocol; only the graph operator changes (joint vs single motif).
5. **Falsifiable prediction**: > 0.099629 → H39; between 0.098942 and 0.099629 →
   H40; ≈ 0.0939 → H41.
6. **What would refute the mechanism**: a joint score at or below both singles
   would falsify complementarity; the single frozen run decides.
