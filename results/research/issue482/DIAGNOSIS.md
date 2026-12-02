# Issue #482 diagnosis

## Observation from #479/#480

The two init-only graph candidates completed the full chain but regressed: graphhub
`R@10=0.101324` (2,510 hits), graphbone `0.098337` (2,436 hits), versus R2 163
`0.102939` (2,550) and R2 123 `0.103585` (2,566). The #479 trace identifies true L1
ranking failure as the largest first-failure class: 12,347 rows, with only 0.4% of those
true L1 codes in rank<20. GraphCoord's existing 32-d coordinate head reads the cumulative
three-level hard vector; no training-time topological term acts directly on the L1 hard
code and encoder.

## Candidate root causes and competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | Local neighborhood fragmentation is a degree-corrected structural role that can supervise L1 without popularity. | target statistics; synthetic ring vs split | SUPPORTED (as target property) |
| H2 | The largest remaining loss is true L1 ordering, not L2/L3 local availability. | #479 trace: L1 first failures and rank distribution | SUPPORTED (observation) |
| H3 | A training-time L1 dual readout improves Recall over GraphCoord. | not yet trained | UNTESTED |
| H4 | Any remaining gap is caused by initialization rather than the training-time L1 path. | #479/#480 regressions with global recoding | INCONCLUSIVE |

## Six pre-training answers

1. **Problem**: L1 hard-code ordering is the largest first-failure class.
2. **Evidence**: #479 same-run trace (12,347 L1 first failures; true L1 rank<20 0.4%).
3. **Why this mechanism**: the dual L1 vector gives a gradient path from a local graph-role
   scalar directly to the selected L1 codebook row and encoder, which GraphCoord lacks.
4. **Difference**: it is not an initialization-only split; it trains the L1 hard assignment
   and encoder through a new scalar target while preserving the original coordinate loss.
5. **Metric**: Stage3 `test_R@10` against `0.1035846923946391`, plus L1 first-failure,
   conditional L2/L3 and `frag_audit_swap_delta`.
6. **Knowledge if negative**: separates "L1 initialization" from "L1 training-time
   supervision" and bounds whether a 0.01 local topology term can move the hard code.

## Engineering findings

- The behavior-graph scanner initially rejected `egofrag.py` because it contained both
  `train.parquet` and graph terms. The train SHA is now verified in the trainer (where the
  file is actually read), and `egofrag.py` has no private graph build.
- The first target implementation used only the requested log2 buckets; its measured
  Spearman was `-0.0813`, failing the issue's hard non-popularity gate. The deterministic
  exact-degree refinement is recorded as `standardization` in `egofrag_stats.json`; the
  final measured values are Pearson `-0.002525` and Spearman `-0.048427`.
- The copied baseline four-rank child returned before training; the entry was fixed to call
  `main()` on child ranks before the formal launch.
- No admission threshold, asset, or frozen Stage2/Stage3 recipe was changed.
