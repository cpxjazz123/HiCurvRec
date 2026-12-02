# Issue #474 diagnosis

## Defect 1: the old size trigger acted on the wrong side

The prior evidence (`results/research/issue471/init_evidence.json` from
`c918874c1`) had `threshold=155`, `size_triggered=[82,122,183]`, and only 3
split codes. Those size-triggered codes have high hit rates in the archived
R2 163 table, while many small zero-hit codes are not touched. The measured
current KMeans hetero values confirm the issue author's mechanism concern:

| quantity | value |
|---|---:|
| training rows | 9,892 |
| hetero median H | 0.896551724137931 |
| old size-triggered | `[82,122,183]` |
| hetero-triggered (size>=30) | 15 codes |
| intersection | empty |
| old size-only | `[82,122,183]` |
| hetero-only | 15 codes |

The hetero-triggered set is disjoint from the old size set. This is the
observed trigger correction, not a claim about Recall.

## Defect 2: distance-based conservation mixed two effects

The old code merged three pairs with the smallest encoding distance, so each
initialization mixed 3 structural splits with 3 non-structural merges. The
new selector uses only `x(p,q)` cross-edge density; encoding distance is not a
selection key. The synthetic selector test has close centers with no cross
edges versus far centers with dense cross edges and requires the latter.

## Evidence after fix

`results/research/issue474/init_evidence.json`:

| quantity | value |
|---|---:|
| splits | 14 |
| unsplittable | 1 (`code 99`, no edges) |
| split-only centers | 270 |
| merge-only centers | 242 |
| both centers | 256 |
| duplicate pairs | 0 |
| minimum center distance | 0.0061892639809818595 |
| centers SHA-256 | `db45d38d19dd1a0a73378da384e46dcc835d5e58b91fd946104c852faebcf40c` |

The 14 splits use 11 component cuts and 3 `fiedler_core` cuts. The 14 merges
record `x`, sizes and `ncut_before`; the largest `x` is 0.2.

## Competing hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H474-1 | The old size trigger selects the wrong, high-hit side and barely activates | SUPPORTED | init evidence; empty intersection |
| H474-2 | Hetero is a useful trigger and selects a disjoint set | SUPPORTED (code-level) | 15 hetero-only codes; synthetic medium-code test |
| H474-3 | Structural cross-density merge selects different pairs than encoding distance | RESOLVED | selector test; `merged` receipt |
| H474-4 | Conservation can keep 256 unique centers under 14 splits | RESOLVED | `split_only=270`, `merge_only=242`, `both=256`, duplicate 0 |
| H474-5 | Deterministic repeated initialization | RESOLVED | two process runs produced identical centers SHA and split/merge records |
| H474-6 | Loss/gradient path is unchanged | RESOLVED | `loss_invariance.json` |
| H474-7 | Future Recall/ER/margin improves | UNTESTED | no training authorized |

## Six pre-training questions

1. **Problem?** The old trigger selected 3/256 high-hit size codes, not the
   internal heterogeneity the mechanism is meant to split; conservation merged
   by encoding distance.
2. **Evidence?** The archived size/hit table plus the exact hetero/old-set
   comparison above.
3. **Why this fix?** It replaces the trigger and merge key while leaving the
   L1/L2/L3 training path untouched.
4. **Difference from #471?** Trigger is L2 residual heterogeneity, not size;
   conservation is graph cross-density, not center distance.
5. **Metric?** Code acceptance: synthetic trigger/merge tests, 256 unique
   centers, zero path, loss/gradient equality and four-rank DDP; future ER,
   margin and zero-hit shares are documented but not executed.
6. **If it fails?** A non-baseline zero path, duplicate centers, or loss
   divergence is an implementation defect; a future low ER without these is a
   valid negative experiment, not a reason to change the trigger again.

## Known limitation

No training is launched. No Recall, collision, ER, margin or Stage3 score is
claimed. The candidate remains queued.
