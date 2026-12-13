# Issue #1147 diagnosis - retrieval-side headroom

## Phenomenon

Phase 1 Stage3 has 24,772 test queries and 2,136 hits@10. Issue #1146 exported
the frozen beam-20 candidates without training:

- raw top-20 hits: 2,673; headroom 537;
- genuine beam-only hits: 2,657; headroom **521**.

Thus 521 targets are already retrieved in the top-20 but not top-10. This is a
ranking problem, not a missing-candidate problem.

## Competing hypotheses

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | Signed reciprocal-graph `F_orth` carries ranking signal among the 20 candidates; a rank-only Borda term recovers at least 8 net hits. | observed 2,135 vs baseline 2,136; control max 2,140; p=0.083. | REFUTED |
| H2 | The headroom is an artifact of fallback filler slots. | #1146 separately counted beam-only slots: hits@20=2,657, headroom=521. Fallback slots are excluded from this issue's prior. | REFUTED |
| H3 | The reciprocal graph is too sparse to affect enough candidates; only 34,710 of 473,704 real candidate pairs are edges, so the prior will be null. | 438,994/473,704 real pairs have no edge; observed 2,135, control max 2,140. | SUPPORTED |

H2 is refuted by the #1146 beam-only recount. H1 and H3 are the two live
explanations; the pre-registered comparison distinguishes them.

## Six pre-training questions (no training in this issue)

1. **Problem**: 521 target items are in the frozen top-20 but outside top-10.
2. **Evidence**: #1146 `EXPORT_CHECK.json` and `CEILING.json`; beam-only
   headroom 521, not fallback-derived.
3. **Mechanism**: signed `F_orth` per reciprocal edge, centered Borda rank, added
   to the existing retrieval rank; no new candidate and no model change.
4. **Difference from prior failed prefix work**: this is retrieval-time
   rank-only reranking; it does not change SID/target, does not use `|F|`, does
   not use a signed exponential, and has no scalar to scan.
5. **Metric**: hits@10 > 2,136, margin >= 8 against 600 degree-matched controls,
   pooled p < 0.05.
6. **If it fails**: `RETRIEVAL_CURVATURE_CLOSED`; the knowledge increment is
   that the reciprocal-edge prior is null/negative even with 521 headroom, and
   the next work must move to graph construction or a new representation.

## Non-goals

No Stage2/SID/Stage3/Stage4 training, no replay, no re-export, no dump
selection, no threshold scan, no seed search. The #1146 dump is the only input.


## Result and neutral convention

The frozen contract uses centered Borda ranks so that a row with no reciprocal
edge is exactly identity. Observed hits@10 = 2,135; the 600 degree-matched
controls have max 2,140 and p=0.08319; margin=-5. All three gates fail.

The issue text does not pin the numerical value of a neutral slot. As a
sensitivity only (not an acceptance run and not used to choose a result), a
literal all-20 `neutral=0` rank gives 2,128, also below the 2,136 baseline. Both
faithful neutral conventions are negative; no re-run or tuning is performed.

## Observed outcome

H1 is REFUTED: observed 2,135, best control 2,140, p 0.08319. H2 remains
REFUTED from #1146. H3 is SUPPORTED by 34,710 edge pairs vs 438,994 neutral
pairs. Per the frozen contract, this closes the retrieval-side curvature line;
no follow-up seed or convention search is authorized.
