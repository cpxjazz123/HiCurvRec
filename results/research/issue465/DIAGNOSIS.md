# Issue #465 diagnosis

## Observation (independent recomputation)

The Issue's same-run `decode_trace_table.csv` was recomputed from the tracked
CSV; `results/research/issue463/trace_evidence.json` records the values:

| quantity | value |
|---|---:|
| rows | 24,772 |
| hits | 1,939 |
| Recall@10 | 0.07827385758114 |
| L1 first drop | 14,253 (57.54 pp) |
| L2 first drop | 7,296 (29.45 pp) |
| L3 first drop | 773 (3.12 pp) |
| full SID absent from beam | 109 (0.44 pp) |
| item outside Top-10 | 402 (1.62 pp) |
| L1 first-drop rank < 20 | 47 / 14,253 (0.33%) |
| L1 first-drop median rank | 72 |

L1 is a real coarse-level discrimination failure, not a beam-width artifact.
The Issue chooses an initialization-only mechanism because previous L1 loss and
assignment-bias arms raised both positive and negative hits and pushed collisions
into the invalid region.

## Competing hypotheses

| ID | Hypothesis | Status before implementation | Evidence |
|---|---|---|---|
| H1 | L1 first-drop is a representation/ordering failure, not beam width | SUPPORTED | trace evidence; rank<20 only 47/14,253 |
| H2 | Neighbour-degree dispersion is only a degree proxy | REFUTED as a sufficient explanation | Spearman `0.466996`; within-bucket std non-zero; degree replacement changes 6,326/9,882 layer assignments |
| H3 | A stratified L1 KMeans initialization can be added without changing loss or gradient paths | UNTESTED before code | implement, then loss/gradient receipt |
| H4 | Local neighbour-label permutation changes `disp` | REFUTED | per-row multiset is preserved; 0/9,882 changed rows, max |Δ| 8.9e-16 |
| H5 | Global degree-label permutation leaves the role unchanged | REFUTED | 9,882/9,882 rows change; mean |Δ| 0.4686 |
| H6 | Constant `disp` degenerates to the baseline KMeans path | UNTESTED before code | single-layer fallback includes all rows and is tested |

## Six pre-training questions

1. **Problem?** 14,253/24,772 rows first lose at L1; previous L1 loss/bias
   mechanisms have a known collision risk.
2. **Evidence?** The recomputed same-run trace: L1 target local rank is ≥20 for
   99.67% of first drops.
3. **Why this mechanism?** Changing only the initial L1 codebook can improve the
   coarse partition before any loss is added; it leaves the training objective
   and gradient path untouched.
4. **Difference from #456/#460/#463?** Those changed L1/L2 assignment costs or
   added structure to the training signal. This changes only the initial L1
   centers and uses neighbour-degree dispersion, not triangle, k-core or
   direction.
5. **Metric?** Code acceptance: known dispersion, non-popularity controls,
   deterministic/layer quota checks, zero-signal bitwise baseline, loss/gradient
   equality, four-rank DDP. Future structure ER and first-layer margin are
   specified but not executed.
6. **If it fails?** A degree-only control or a loss/gradient difference would
   identify the mechanism as popularity or a framework change; neither is
   admitted as a valid result.

## Mechanism-to-root-cause path

The mechanism targets the L1 codebook partition, not the ranking head or loss.
The expected direct effect is a different initial coarse partition; the loss,
quantization objective, coordinate readout and gradient path remain baseline.
This is a code-level causal path, not a claim about Recall or an executed
training result.

## Known limitation

The Issue requires no training; no structure ER, L1 margin, collision or Stage3
score is claimed here. `#465` is queued behind the three implemented candidates
and must not be trained concurrently.
