# Issue #485 diagnosis

## Observation

The issue supplies the same-run table on 24,772 test rows:

| candidate | intervention | R@10 | L1 / L2 / L3 first failures | cond L2\|L1 | cond L3\|L2 |
|---|---|---:|---:|---:|---:|
| R2 123 | behaviour baseline | 0.1035846924 | 12,117 / 8,353 / 995 | — | — |
| R2 163 | GraphCoord | 0.1029388019 | 12,318 / 8,108 / 1,038 | 0.3490 | 0.7612 |
| #479 graphhub | L2 init | 0.1013240756 | 12,347 / 8,189 / 1,028 | 0.3409 | 0.7573 |
| #480 graphbone | L1 init | 0.0983368319 | 12,566 / 7,982 / 1,039 | 0.3461 | 0.7540 |
| #482 graphfrag | L1 dual fragmentation | 0.0988616180 | 12,231 / 8,364 / 977 | 0.3331 | 0.7661 |

The #482 intervention improved L1 and L3 first failures relative to R2 163 but lost 256
L2 survivors; the final recall fell by 101 hits. That is an observation, not a causal
identification.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | 4-ring square clustering is a degree-corrected local role, not popularity. | `graphsq_stats.json`: Pearson `0.01897`, Spearman `0.04070`; pure C4/C5 test | SUPPORTED |
| H2 | L2 residual ordering, not L1 initialization, is the actionable bottleneck. | #482 L2 first failures +256; conditional L2 drop; R2 123/163 paired L2 +54 | SUPPORTED (observational) |
| H3 | A 0.01 L2 dual square-cluster readout moves the L2 hard code and improves Stage3 R@10 over GraphCoord. | not trained yet | UNTESTED |
| H4 | The regression is caused by global recoding/initialization alone, so no training-time L2 path can help. | #479/#480 init-only regressions and #482 partial L1 gain | INCONCLUSIVE |
| H5 | Any apparent gain is degree popularity in disguise. | target correlations after bucket standardization | REFUTED for the target |

## Root-cause evidence used

- `results/research/issue482/stage3_analysis.json` and its Stage3 trace: L2 first failures
  `8,108 -> 8,364`, conditional `L2|L1` `0.3490 -> 0.3331`.
- Issue #485 paired-swap table: R2 123 vs R2 163 net advantage at L2 `+54` and L3 `+27`.
- Target diagnostics: 9,922 nodes, 115,364 undirected edges, 9 isolated and 31 leaves
  masked, 9,882 valid; non-zero C4 for 9,755 valid nodes; 28,566,452 four-cycles;
  Pearson after bucket standardization `0.018968`, Spearman `0.040698`.
- Synthetic same-degree check: pure 4-cycle `C4=1`, pure 5-cycle `C4=0` (both degree 2,
  zero triangles).

## Six pre-training answers

1. **Specific problem**: L2 residual hard-code ordering.
2. **Evidence**: #482 L2 first failures rose while L1/L3 improved; conditional `L2|L1`
   fell; paired R2 123 advantage is concentrated at L2.
3. **Mechanism action**: the L2 dual vector carries a gradient to the encoder and the
   selected L2 codebook row, so the L2 assignment itself receives local 4-ring supervision.
4. **Substantive difference**: #482 used 1-hop fragmentation on L1; this uses 4-ring square
   closure on L2 with a different codebook gradient destination.
5. **Resolution metric**: Stage3 `test_R@10`, L2 first-failure count, conditional `L2|L1`,
   plus `sq_audit_swap_delta`.
6. **Knowledge if negative**: distinguishes L2 codebook availability from L2 ordering and
   measures whether a small local structural term can move the hard L2 code.

## What remains uncertain

Whether the L2 codebook has enough unused capacity for the supervised rows to move, and
whether the 0.01 scalar term is strong enough to change the hard assignment rather than
only the encoder representation. The audit swap delta and per-layer occupancy will
distinguish those cases.
