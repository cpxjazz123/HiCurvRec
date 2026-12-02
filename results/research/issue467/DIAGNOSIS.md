# Issue #467 diagnosis

## Observation

The Issue reports L3 first-drop 1,038 rows (4.2%) for R2 163, with 100% of
those targets at local rank <20 (median 1–2). This is a fine-grained sibling
competition under the same L1+L2 prefix, not a beam-width failure. The
mechanism is explicitly low-ceiling: 198 rows are extension-code mismatches and
560 are Top-10 item-ordering issues.

## Competing hypotheses

| ID | Hypothesis | Status before implementation | Evidence |
|---|---|---|---|
| H1 | L3 first-drop is a near-neighbour assignment problem, not an absent candidate | SUPPORTED | Issue's same-run table; local rank <20 |
| H2 | Prominence is just degree/popularity | REFUTED as sufficient | Spearman `0.8596`; within-degree std non-zero; degree replacement differs |
| H3 | Prominence is the same as tau or truss | REFUTED | Spearman `0.0657` vs tau and `0.2397` vs truss |
| H4 | Degree-label permutation leaves prominence unchanged | REFUTED | 9,283/9,842 compared rows change; mean |Δ| `0.4739` |
| H5 | L3 item×code bias at eta=0.01 changes L3 choices while L1/L2 stay equal | UNTESTED before code | seed 0: 7 L3 changes; L1/L2 0 |
| H6 | Clearing the prior before export keeps export statistics valid | RESOLVED by test | clear-before-export + consistency assertions |

## Six pre-training questions

1. **Problem?** L3 first-drop is the remaining structural assignment loss after
   L1/L2 work.
2. **Evidence?** 1,038 rows; local rank <20 for all L3 first-drops.
3. **Why this mechanism?** L3 uses the only public Sinkhorn rule and has never
   had an explicit item×code structural term; a detached prominence bias can
   alter its hard choice without changing the loss.
4. **Difference from earlier arms?** It uses within-neighbourhood relative
   degree at L3, not L1/L2 and not tau/truss/k-core/direction/degree spread.
5. **Metric?** Code acceptance and the documented ER/conditional-L3/margin
   contract; Stage3 is not run.
6. **If it fails?** A degree-only or tau/truss-identical control would reject the
   signal; a loss/gradient change would reject the framework claim.

## Known limitation

L3 token changes can alter only the final residual and not L1/L2; the Issue's
batch-level L1/L2 equality is checked on seed 0. The theoretical L3 ceiling is
about 4.2 pp and no training/Recall/ER result is produced here.
