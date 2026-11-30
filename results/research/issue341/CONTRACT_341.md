# Issue #341 — analysis contract (frozen before the analysis code)

This issue is analysis-only. The contract fixes the operational definitions, the denominators and
the expected artifacts; it never changes the frozen SIDs, the beam, the training tables or any
Stage2/Stage3 source.

## Inputs (immutable, by sha256)

|input|path|binding|
|---|---|---|
|hardT SID|`_runs/stage2_ad6cf8fc…/TIGER_2018_hardT_rq/result/item_sids.json`|`b8938dbc…` (R2 132)|
|hardC SID|`_runs/stage2_4ef9375e…/TIGER_2018_hardC_rq/result/item_sids.json`|`3325e5e2…` (R2 133)|
|reference SID (mining)|`_runs/stage2_dcb6889…/TIGER_2018_beh_rq/result/item_sids.json`|`a4aae887…`|
|hardT table|`results/research/issue340/branch_table340_cand.npz`|`1b0856fb…` (TABLES_340.json)|
|hardC table|`results/research/issue340/branch_table340_ctrl.npz`|`8c3e9de0…` (TABLES_340.json)|
|test rows|`results/stage0_build_parquet_2018/test.parquet`|24,772 rows|
|decoded ranks|the fixed-beam generations (`Nov-30-2026_15-14-00`, `15-15-39`)|rank_mismatches 0|

## Definitions

1. **Test pair**: `(anchor, target) = (seen_history[-1], target)`; 24,772 rows; the row identity is
   `global_row` = the test.parquet row.
2. **SID tokens**: the dataset shifts every SID component by +1 (`item2code`), so all beam tokens
   are the shifted tokens; the raw SID in `item_sids.json` is `token - 1`.
3. **Positive set of a training anchor**: the `pos_curv` column of the branch table (the branch
   loss uses `BRANCH_SELECT="curv"`).
4. **Training negatives**: the `negatives` column (the ordinary negatives) and the `hard` column
   (the K=2 extra hard negatives, the object of this issue).
5. **Match levels of a test pair** (denominators always stated):
   - `exact`: the anchor is a table anchor AND the target is in the anchor's positive set;
   - `anchor_only`: the anchor is a table anchor but the target is not in the positive set;
   - `prefix_level`: the anchor is not a table anchor, but at least one training hard negative
     shares the same L1 prefix as the test target (in the reference SID);
   - `unmatched`: everything else.
6. **True L1 in beam**: at the L2 step of the replay, the open beam still contains a slot whose
   generated prefix equals the target's true L1 token (`L1_survived` in the trace).
7. **Same-parent L2 competitors** (only for the rows with the true L1 in beam): at the L2 step the
   candidate score of any token `x` under the true-L1 parent is `parent_beam_score + logprob(x)`.
   - `occupying`: the token is one of the 20 candidate slots (the first 20 non-EOS entries of the
     top-40) and its score is strictly greater than the true L2's;
   - `near`: the token is in the top-40 but not in the 20 slots and its score is strictly greater
     than the true L2's;
   - `tie`: the token's logprob equals the true L2's (the strict `>` rank excludes it);
   - `all-rank`: the trace's `L2_rank` = the number of vocabulary tokens with a strictly greater
     score under the parent (the upper bound on the competitors).
   - `cross-L1 pruned`: the true L1 is not in beam at the L2 step (no same-parent competitors can
     exist). The candidate slot tokens are read from the replay's own top-40, so no competition is
     inferred from a score column that does not exist.
8. **True-prefix illegality**: the target's SID must exist in the code file (the dataset raises
   otherwise) and every prefix of an existing SID is legal; the count is therefore reported as a
   measured 0 with its denominator. The rows without the true L1 in beam are reported separately
   (they cannot be scored for the L2 competition).
9. **Negative mapping**: every training negative item maps to its trained SID (L1,L2) and to the
   reference SID (L1,L2); a **prefix change** is `prefix_ref != prefix_trained`.
10. **Overlap**: a test row is **prefix-covered** by a negative iff the negative's trained
    (L1,L2) equals some competitor's (true_L1, competitor_L2) prefix. It is **item-covered** iff
    that prefix's item set contains the negative item; the item-level claim is only made when the
    prefix maps to exactly one item (the beam cannot distinguish items inside a shared prefix).
11. **Matched ordinary-negative reference**: for every exact-match test row, the same K=2 budget is
    drawn deterministically from the same legal pool (the same-L1/different-L2 items excluding the
    anchor, the anchor's observed targets and its direct neighbours), matched on the frequency:
    the pool is sorted by `(|freq(item) - freq(trained negative)|, item id)` and the first two
    distinct items are taken. The frequencies are the training split out-degrees; the draw never
    reuses a trained negative.
12. **Per-user interval**: the rows are grouped by the test `user` column; a 2,000-draw bootstrap
    resamples users with replacement; the reported interval is the 2.5/97.5 percentile of the
    resampled statistic (rates recomputed over the resampled rows).
13. **Reconciliation categories** (mutually exclusive, assigned in this order over the matched rows
    with the true L1 in beam; rows without usable beam data are `unidentifiable`):
    - `coverage_with_effect` / `coverage_without_effect`: at least one trained hard-negative prefix
      equals an occupying/near competitor prefix (the correct L2 survived / was pruned);
    - `prefix_misaligned_same_parent`: a hard negative shares the trained parent L1 but no trained
      prefix is a competitor;
    - `post_training_prefix_change`: no trained L1 alignment, but a hard negative shares the
      reference L1 of the test target (the mining alignment was lost by the trained SID);
    - `sampling_mismatch`: neither alignment — the negatives were mined for another target.
14. **No training, no SID/beam change.** No test outcome is written back to the training tables.

## Artifacts

- `identity_341.py` → `IDENTITY_341.json` (C1/C2)
- `competitors_341.py` → `COMPETITORS_<arm>.npz` + `.json` (C4)
- `tables_341.py` → `TABLES_341.json` (C3: reconstruction, IDs, fallbacks, coverage)
- `analysis_341.py` → `ANALYSIS_341.json` + `TABLES_341_OVERLAP.json` (C5/C6)
- `tests_341.py` — deterministic checks of the primitives used above
- `VERDICT.md` (C7)
