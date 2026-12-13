# Issue #1157 gate correction and freeze

## Two distinct criteria

1. **Stage2 SID token freeze**: final `item_sids.json` L1 column must equal the
   authoritative Phase-1 SID on 9,922/9,922 items. This is an export-identity
   check. #1156 passed: 0 mismatches, `stage2_changed=0`,
   `rewritten_from_checkpoint=false`.
2. **Stage3 behavioral L1 hits**: the number of evaluation users whose first
   generated token survives at rank 10. This is a model behavior statistic, not
   a token-table identity check. #1156 measured 10,410 vs Phase-1 11,604.

`L1 hits != 11,604` does not mean the SID table changed. It means the T5
generator's joint sequence/beam behavior did not reproduce the Phase-1 aggregate
first-hop count. The two checks must not be collapsed into one gate.

## Corrected verdict for #1156

Because export identity and protocol passed, and `full=1,857 <= 2,136`, #1156 is
**NEGATIVE_VALID**. The original `INVALID_PREFIX_COUNT_FREEZE` label is retained
in the original #1156 files; the correction is recorded only in
`RECLASSIFICATION.json` and this ledger.

## Stage-2 curvature channel freeze

The v60 family and the current Stage-2 graph-curvature prefix/residual
fine-tuning route are formally stopped. No Stage3 rerank, no parameter tuning,
no repeated run, and no new training directory are allowed.

## Machine-checkable reopening conditions

Reopening requires **all** of:

1. A new Stage-2 mechanism, not a v60-family variant.
2. The new mechanism either keeps the SID string stable, or its pre-registered
   evidence shows `L2|L1` increases while `L1 hits` does not decrease.
3. Any attribution run has a per-query prediction dump channel before Stage3;
   COUNT_ONLY alone is insufficient for a pure-query half-split and will remain
   `ATTRIBUTION_UNDERPOWERED`.

No reopening is authorized by #1157 itself; these are preregistered conditions
for a future issue.
