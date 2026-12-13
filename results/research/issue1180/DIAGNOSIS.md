# Issue #1180 Stage-2 diagnosis - v63 CLCS export collision

Formal run `stage2_93bd8c735c2842d68e795cf0799e273f` completed all 1000
epochs on one visible GPU and reached the export gate. The gate failed:

- raw code uniqueness: **5,191 / 9,922** (collision **0.476819**)
- L1 unique: **195**, max bucket **1,161**
- L2 unique: **233**, max bucket **707**
- L3 unique: **209**, max bucket **873**
- target coverage: **0.206813**
- final graph loss: **0.0139225**, graph weight **0.02**

The failure is not a prefix leak or a G1 violation: the terminal error occurs
before a candidate SID exists, because the cell-locked suffix permutation cannot
make four-code rows unique when the raw L3 space already has a 47.68% collision.
The L1 histogram is also collapsed (195 used cells, one cell holding 1,161 items),
so a suffix-only permutation has no capacity to recover a unique four-code SID.

## Non-tuning next hypothesis

Do not alter weights, thresholds or the target. The next version should make
the L1/L2 prefix assignment capacity-aware before the v63 suffix stage, or
reserve a fixed unique suffix per L1/L2 cell with an explicit capacity check.
That is a structural change to the allocation, not a per-motif switch or a
post-hoc rerank.
