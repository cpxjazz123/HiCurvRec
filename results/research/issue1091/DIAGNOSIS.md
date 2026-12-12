# Issue #1091 diagnosis - recip v37 L1 0.05

## Phenomenon

recip v36 is the only positive arm (full 2,142 vs 2,136), but its first-loss
decomposition worsened L1→L2 (+546), L2→L3 (+678), and L3→full (+307).  L1 is
13,141 while L1-first-loss is 11,631, suggesting the L1 prior at 0.1 is too
strong and changes downstream allocation.

## Competing hypotheses

| id | statement | status |
|---|---|---|
| H10 | Lowering recip L1 strength to 0.05 recovers conditional conversion and increases full. | UNTESTED |
| H11 | The L3 additive bias at 0.1 is the limiting factor; L1 change alone will not help. | UNTESTED |
| H12 | v36's +6 is not a stable gain and no L1-strength change will strengthen it. | UNTESTED |

## Six questions

1. **Problem:** strengthen the only positive recip arm without changing the L3 bias.
2. **Evidence:** v36 layer hits and first-loss increments; L1 0.1 is the only
   changed strength in v37.
3. **Mechanism:** lower the v26 L1 additive bias while keeping L3 bias, target,
   calibration and gate fixed.
4. **Difference:** exactly `L1 0.1→0.05`; no residual, no new geometry.
5. **Metric:** later pilot full > 2,136, L1/L2 >= v26, L3|L2 improves.
6. **Knowledge if negative:** stop recip L1-strength variants and return to a
   higher-level mechanism.

No Stage2/SID/Stage3/Stage4/R2 in this issue.
