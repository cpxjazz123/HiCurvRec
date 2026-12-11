# Issue #1062 diagnosis and pre-implementation questions

## Observed failure

#1061 v25 recip pilot: full 2,028 vs Phase 1 2,136; L1 10,309 vs 11,604
(-1,295). v25 improved over v24 (+75 full, +352 L1) but did not recover the
first-level survivors.

## Competing explanations

| id | explanation | status | evidence |
|---|---|---|---|
| H1 | The v25 target-builder family replaced the Phase 1 target support; this is the dominant remaining L1 harm. | SUPPORTED | #1061 `LAYER_DIAGNOSIS.md`, `SID_CHANGE.json`: 99.70% L1-prefix change vs Phase 1 for both v24/v25 |
| H2 | The long-range edge kernel alone caused the remaining L1 loss. | REFUTED (as sole cause) | local preservation recovered only 352/1,647; v25 still differs from Phase 1 at 99.70% L1 |
| H3 | A graph-derived signal in the L1 assignment cost can change L1 without replacing the Phase 1 target. | UNTESTED (implementation issue) | this contract |
| H0 | Any signal on the frozen target is neutral. | UNTESTED | g=0/phase tests distinguish |

## Six questions

1. **Problem:** remove the target-builder confound and test an L1-cost graph
   signal while keeping the Phase 1 target bitwise.
2. **Evidence:** #1061 shows the remaining loss is L1-dominated and the target
   family, not just the long-range kernel, changed the L1 partition.
3. **Mechanism:** the signal is an additive bias on the L1 distance matrix; it
   uses the canonical graph and frozen target, and does not build a target.
4. **Difference:** v24/v25 changed the target support; v26 changes only the L1
   assignment cost after the frozen target and base model are fixed.
5. **Metric:** this issue has no training metric; it must pass target/g0,
   weight, bias, mutation, and model-identity checks.
6. **Knowledge if later training fails:** separates target-support damage from
   an L1-cost signal; a negative training result would not be attributable to a
   new target builder.

## No-training boundary

The issue explicitly says “本 Issue 只实现，不训练” and “不跑 Stage2/Stage3/SID/
Stage4/R2”. No GPU training is performed here.
