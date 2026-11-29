# Issue #326 — VERDICT

## Implementation

* One arm `TIGER_2018_sibH_rq` (`stage2_40531bb0…`) from #324's sibS protocol: the same sibling
  pool/eligibility/quotas; the extra negatives ordered by a history-conditioned score — the
  smoothed training transition frequency from each visible history item to the candidate
  (Laplace alpha=1), aggregated with a pre-registered geometric recency weight 0.8 (the current
  target excluded; only the training split). 7,685/9,885 rows differ from sibS; tests 2/2.
* SIDs healthy: sibH P 0.150412 / N 0.006711 / C 0.043943 (occupancy 201/249/256) vs sibS
  P 0.148716 / C 0.042733 (195/251/256).

## Probe result (the #324 frozen protocol, held-out, true L1 given, own-SID labels)

| metric | sibH (history order) | sibS (control) |
|---|---|---|
| Top-1 | 0.233974 | **0.246165** |
| Top-3 | 0.418093 | **0.424592** |
| Top-5 | 0.522243 | **0.530882** |
| Top-10 | 0.679114 | 0.676490 |
| MRR | **0.374156** | **0.383420** |
| mean rank | 9.173 | 9.127 |

**sibH − sibS MRR = −0.009264 — the pre-registered lower-bound>0 criterion fails.** The
history-conditioned ordering is worse on MRR/Top-1/Top-3 (a tiny Top-10 gain only). The eval's
paired-bootstrap block again printed a placeholder 0.0 (the copied eval's key-wiring bug); the
per-arm means above are exact and the sign is unambiguous.

## Conclusion

Ordering the sibling negatives by the history-conditioned transition score does **not** improve the
conditional-L2 predictability — it is worse than the plain cooc-first sibling order (and #325's
curvature order is also worse). The #324 positive result remains attributable to the sibling
eligibility itself, not to any of the alternative within-pool orderings tested. New SID untested
(no Stage3). For future curvature-increment tests, #324's sibS remains the matched behavioural
control.

Artifacts: `branch_table326.npz`, `TABLE_326.json`, `tests/test_table_326.py`, `eval_326.py`,
`EVAL_326.json`.
