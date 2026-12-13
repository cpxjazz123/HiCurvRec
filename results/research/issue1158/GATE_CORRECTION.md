# Issue #1158 - #1157 gate correction

## Why the #1157 reopening clauses fail

1. **“Keep the SID string unchanged” is vacuous.** If all 9,922 SID rows are
   bitwise identical to Phase-1, Stage3 receives identical inputs and targets;
   with the same seed the metrics are identical, so the mechanism is
   unobservable.
2. **“`L2|L1` up and `L1 hits` not down” is a post-run behavior test.** Stage3
   `L1 hits` is produced by the T5 joint generator and beam-20 ranking; #1156
   showed that a frozen token table does not freeze behavioral L1. It cannot be
   checked in a no-training first-segment contract.

## G1-G4 offline admission gate

### G1 - dual-column prefix freeze

The mechanism must leave **SID columns 1 and 2** exactly equal to Phase-1:
`col1=0/9,922`, `col2=0/9,922` differences. Only column 3 may change. This is a
pre-training, bitwise assertion on the generated SID table, not a Stage3 metric.

### G2 - exposure quantification

Report per-level Jaccard similarity `J1/J2/J3` between the new SID columns and
Phase-1. G1 implies `J1=J2=1.0`; report `J3` and the L3 unique/collision counts.

### G3 - attribution channel pre-authorization

Any attribution run must pre-authorize a per-query prediction dump. Under
`COUNT_ONLY`, half-split attribution is `ATTRIBUTION_UNDERPOWERED` and cannot be
used as a positive claim.

### G4 - trade-off mechanism

The hypothesis must explicitly explain the repeated structural trade-off:
changing SID raises `L3|L2` (`+0.0405..+0.1094`) while lowering `L1` in 8/8 runs.
“Observed before” is not an explanation; the mechanism must state the causal
path through Stage2 code assignment and Stage3 joint generation.

## Freeze

The entire v60 family and the current “frozen prefix / residual-stream shape”
route are frozen. No rerun, tuning, new training directory, Stage3 rerank, or
inference-time post-processing is authorized before a complete G1-G4 hypothesis.

## Template

The blank hypothesis slot is in `HYPOTHESIS_TEMPLATE.md`. This issue remains
OPEN until a complete proposal is filed; the freeze and gate do not by themselves
authorize a v61 run.
