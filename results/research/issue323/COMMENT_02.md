## #323 — result: the beam-score deficit is the conditional L2 token (~3 nats), not L1 or EOS

Teacher-forced per-token decomposition of the L2-pruned samples (seven models; boundary = the 20th
final beam; positive = the true path is worse at that token; diagnostic, not R@10):

| model | token 1 (L1) | **token 2 (L2)** | token 3 (L3) | token 4 (EOS) |
|---|---|---|---|---|
| base | +0.866 | **+3.153** | +0.613 | −0.294 |
| rq | +1.034 | **+2.891** | +0.230 | −0.201 |
| beh/2ad | +1.452 | **+3.254** | +0.583 | −0.198 |
| beh/dcb | +0.519 | **+2.692** | +0.149 | −0.449 |
| rgeo | +1.030 | **+3.252** | +0.279 | −0.215 |
| brM2 | +1.064 | **+2.844** | +0.218 | −0.209 |
| brLH | +1.103 | **+3.377** | +0.280 | −0.191 |

In the same-L1 boundary subsample (7–11 % of rows) the L2 deficit is unchanged (2.7–3.7 nats; L1 = 0
by construction) — the deficit is the **conditional L2 score**, not L1 accumulation; at EOS the
true path is better, so the merge is not the cause. The next target worth testing is therefore the
same-L1 conditional L2 score; since #320 showed graph signals do not rank the true L2 better, an
effective mechanism would have to change the model's conditional L2 scoring itself (model-level,
not retrieval-graph). Teacher-forced diagnostic; final-score reconciliation approximate.
Evidence: `results/research/issue323/{ANALYSIS_323.json,analysis_323.py,VERDICT.md}`.
