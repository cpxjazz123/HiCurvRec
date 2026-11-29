## #322 — result: the funnel fails at the L2 prefix's score/merge, not at L3 legality or ranking

On #321's L2-restored samples (seven models; forced L2 with its original score; a forced-L3
variant):

| model | L2-pruned | true L3 candidate | L3 in beam | SID in final 20 | item Top10 (L2) | (L2+L3) |
|---|---|---|---|---|---|---|
| base | 6,050 | 6,050 | 104 | 67 | 0 | 0 |
| rq | 5,149 | 5,149 | 177 | 89 | 0 | 0 |
| beh/2ad | 7,213 | 7,213 | 66 | 49 | 0 | 0 |
| beh/dcb | 7,329 | 7,329 | 315 | 222 | 4 | 4 |
| rgeo | 6,103 | 6,103 | 168 | 113 | 0 | 1 |
| brM2 | 6,448 | 6,448 | 194 | 115 | 0 | 0 |
| brLH | 6,546 | 6,546 | 157 | 106 | 0 | 0 |

The true L3 is the **top-1 continuation** given the true L2 prefix in every group (rank median
0.0), yet the extension rarely enters the beam and the SID rarely reaches the final 20, because the
forced prefix carries its original low cumulative score in the last slot. The item Top10 stays ~0
even with L2+L3 forced. Coverage note: #321's ~99.7 % and #320's 15–29 % use different denominators
and are not interchangeable.

**Conclusion**: the remaining failures are the true L2 prefix's score/merge, not L3 legality or
ranking. With #320 showing no stable training-graph signal to lift that score, there is **not
enough basis for a single follow-up mechanism**; a model-level scoring change would be needed, not
a retrieval-graph intervention. Diagnostic only; official R@10 unchanged.
Evidence: `results/research/issue322/{REPLAY_322.json,replay_322.py,VERDICT.md}`.
