# Issue #496 diagnosis

## Observation

Two single-motif spectral targets are complementary on the same rows:

| candidate | motif | coverage | R@10 | L1 first failures | L2 first failures | conditional L2\|L1 |
|---|---|---:|---:|---:|---:|---:|
| #488 `graphm3` | `A_△` | 79.14% | 0.099629 | 12,271 | 8,104 | 0.3517 |
| #495 `graphm4` | `A_□` | 98.32% | 0.093089 | 11,932 | 8,461 | 0.3410 |
| R2 163 | plain `A` | 99.91% | 0.102939 | 12,318 | 8,108 | 0.3490 |

The triangle motif gives the best L2 precision; the 4-ring motif gives the best
L1 coverage.  Neither alone reaches R2 163.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H27 | The two motifs are complementary and their normalized fusion beats both singles. | the table above | UNTESTED |
| H28 | The fusion is dominated by the 4-ring term (0.3 weight but 5x the edges) and behaves like #495. | #495/#488 results | UNTESTED |
| H29 | The fusion is dominated by the triangle term and behaves like #488. | #488 result | UNTESTED |
| H30 | Motif identity matters less than coverage; fusion recovers #495's L1 but loses #488's L2. | first-failure columns | UNTESTED |

## Root-cause evidence used

- `results/research/issue488/stage3_analysis.json` and
  `results/research/issue495/stage3_analysis.json`: exact first-failure splits.
- `results/research/issue496/graphm34_stats.json`: joint coverage 9,761 / 161
  masked; 2,070 triangle-free and 167 square-free nodes.

## Six pre-training answers

1. **Specific problem**: can the complementary single motifs be combined into one
   target that dominates both?
2. **Evidence**: #488 wins L2 precision, #495 wins L1 coverage; both beat
   `base_rq`.
3. **Mechanism action**: independently degree-normalize both operators and fuse
   them 0.7/0.3 before the `S + 0.5 S²` propagation, so a node's coordinate
   depends on both closure types without one edge-count dominating.
4. **Substantive difference**: same readout/ramp/rank as #488/#495; only the
   operator changes.
5. **Resolution metric**: `test_R@10` paired against `base_rq`, `graphm3`,
   `graphm4`, R2 163 and R2 123 plus the layered decomposition.
6. **Knowledge if negative**: tells whether the single-motif results are
   additive or whether the dominant motif simply wins.
