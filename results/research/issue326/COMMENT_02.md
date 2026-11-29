## #326 — result: history-conditioned ordering of the sibling negatives is a negative result

One arm (`stage2_40531bb0…`) from #324's sibS protocol: the extra negatives ordered by a
history-conditioned score (smoothed training transition frequency from the visible history items,
recency weight 0.8, alpha 1; train split only; 7,685/9,885 rows differ; tests 2/2). SIDs healthy:
sibH P 0.150412/C 0.043943 (occ 201/249/256) vs sibS P 0.148716/C 0.042733.

| metric | sibH (history) | sibS (control) |
|---|---|---|
| Top-1 | 0.233974 | **0.246165** |
| Top-3 | 0.418093 | **0.424592** |
| Top-10 | 0.679114 | 0.676490 |
| MRR | **0.374156** | **0.383420** |
| mean rank | 9.173 | 9.127 |

**sibH − sibS MRR = −0.009264** — the lower-bound>0 criterion fails; the history-conditioned
order is worse on MRR/Top-1/Top-3. Combined with #325 (curvature worse), the #324 gain is
attributable to the sibling eligibility itself, not to any within-pool ordering tested. The eval's
paired block again printed a placeholder 0.0 (copy bug); per-arm means exact. New SID untested (no
Stage3); #324 sibS remains the behavioural control for future curvature tests.
Evidence: `results/research/issue326/{EVAL_326.json,VERDICT.md,TABLE_326.json,tests/}`.
