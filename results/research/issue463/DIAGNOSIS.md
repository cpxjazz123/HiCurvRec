# Issue #463 diagnosis

## Observation (independent recomputation)

The Issue's same-run `decode_trace_table.csv` was recomputed from the tracked
CSV; `results/research/issue463/trace_evidence.json` records the exact values:

| quantity | value |
|---|---:|
| rows | 24,772 |
| hits | 1,939 |
| Recall@10 | 0.07827385758114 |
| first drop L1 | 14,253 (57.5%) |
| first drop L2 | 7,296 (29.5%) |
| first drop L3 | 773 (3.1%) |
| full SID absent from final beam | 109 (0.44%) |
| final SID present but item outside Top-10 | 402 (1.6%) |
| L1 first-drop target rank < 20 | 47 / 14,253 (0.33%) |
| L1 first-drop median local rank | 72 (p25 40, p75 124) |
| L2 first-drop target rank < 20 | 4,472 / 7,296 (61.3%) |
| L3 first-drop target rank < 20 | 731 / 773 (94.6%) |

The L1 shape is a representation/ordering failure, not a beam-width artifact:
99.67% of L1 first-drop targets are outside the local top-20. The L2/L3 shape
is the opposite: most targets are inside the local top-20 and lose in global
beam competition.

## Competing hypotheses

| ID | Hypothesis | Status before implementation | Evidence |
|---|---|---|---|
| H1 | L1 first-drop is a representation/ordering failure, not a beam-width failure | SUPPORTED | trace evidence; rank <20 only 47/14,253 |
| H2 | The observed L1 drop is explained by a simple popularity/degree proxy | REFUTED as a sufficient explanation | full-graph asym vs out+in Spearman `-0.002026`; within-bucket variance; degree replacement control differs |
| H3 | A L1 item×code bias can change L1 hard choices without touching L2/L3 assignment costs | UNTESTED before code | implement and test on deterministic batch |
| H4 | Clearing the prior before export keeps export statistics valid | RESOLVED by design and test | `clear_asym_prior()` before export; consistency assertion |
| H5 | A L1 token change must always leave L2/L3 tokens unchanged | REFUTED | downstream residual changes; only the batch-level boundary test is claimed |
| H6 | Directed asym carries information beyond degree | SUPPORTED as a static signal | 8,436/9,882 role values change under direction permutation; mean abs change 0.3114; degree-bucket std non-zero |

## Six pre-training questions

1. **Problem?** 14,253/24,772 rows first lose at L1 in the referenced graphcoord
   run; the issue targets L1 assignment.
2. **Evidence?** The issue's decode table, independently recomputed: L1 local
   rank is ≥20 for 99.67% of L1 first drops.
3. **Why this mechanism?** The L1 cost has not used transition direction. The
   item×code `(asym_i - asymbar_k)^2` term changes which L1 code is selected
   based on a non-degree role, without adding a head or a new loss.
4. **Difference from #456/#460?** Those injected a triangle code-side bias or a
   k-core L2 bias. This candidate injects an item×code term only at L1 and uses
   forward/reverse direction, not undirected topology.
5. **Metric?** Code acceptance: L1 hard change at fixed `eta=0.01`, finite
   gradients, zero-eta bitwise baseline, masked/zero-mass safety, four-rank DDP,
   export consistency. The structure ER (`pos/neg/er`) is specified but not
   trained here; Stage3 R@10 is not authorized by this Issue.
6. **If it fails?** A zero-token change at the fixed eta would show the
   item×code scale is too weak for the frozen L1 distances; a degree-only
   control would show the role is a popularity proxy. Either outcome narrows
   the next mechanism.

## Mechanism-to-root-cause path

The bias is a function of the L1 distance matrix and per-item asym. It changes
the L1 hard `argmin` while leaving the public Sinkhorn hard rule and L2/L3 cost
terms untouched. The expected direct effect is L1 token redistribution; the
downstream residuals can change, so L2/L3 token invariance is tested only on a
constructed batch where no downstream boundary is crossed. This is a code-level
causal path, not a claim about Recall.

## Known limitation

A L1 hard token change replaces the quantized vector; the residual to L2 is
different in general. Therefore no universal "L2/L3 token equal" claim is made.
The Issue's batch-level check is satisfied by `tests/test_graphasym.py` with
seed 1306 and fixed `eta=0.01`: 3 L1 tokens change, 0 L2/L3 tokens change.
