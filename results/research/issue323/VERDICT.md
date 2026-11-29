# Issue #323 — VERDICT

## Setup

Seven protocol-comparable 2018 models; the original search replays (the true L1 survived, the true
L2 pruned subset); teacher-forced per-token log-probs of the true full SID (3 digits + EOS) and of
the final-beam boundary competitor (the 20th beam), plus the final beam scores. Per-token deficit =
logp(boundary) − logp(true); positive means the true path is worse at that token. The teacher-forced
scoring is diagnostic only (the true path is not in the original beam); it is not R@10.

## Per-token deficit (mean over the L2-pruned rows; same-L1 subsample in parentheses)

| model | L2-pruned rows | same-L1 boundary share | token 1 (L1) | **token 2 (L2)** | token 3 (L3) | token 4 (EOS) | final Δ (true−boundary) |
|---|---|---|---|---|---|---|---|
| base | 7,484 | 7.2 % | +0.866 | **+3.153** (3.384) | +0.613 | −0.294 | −1.084 |
| rq | 5,958 | 7.2 % | +1.034 | **+2.891** (3.401) | +0.230 | −0.201 | −0.989 |
| beh/2ad | 8,712 | 9.4 % | +1.452 | **+3.254** (3.668) | +0.583 | −0.198 | −1.271 |
| beh/dcb | 8,353 | 8.9 % | +0.519 | **+2.692** (2.710) | +0.149 | −0.449 | −0.727 |
| rgeo | 6,921 | 11.1 % | +1.030 | **+3.252** (3.413) | +0.279 | −0.215 | −1.085 |
| brM2 | 7,303 | 9.5 % | +1.064 | **+2.844** (3.235) | +0.218 | −0.209 | −0.978 |
| brLH | 7,296 | 10.1 % | +1.103 | **+3.377** (3.595) | +0.280 | −0.191 | −1.141 |

* **The L2 token carries the dominant deficit (~2.7–3.4 nats)**; within the same-L1 boundary
  subsample it is just as large (2.7–3.7 nats, token 1 = 0 by construction) — the deficit is the
  **conditional L2 score**, not L1 accumulation.
* The L3 token adds 0.15–0.6 nats; at EOS the true path is actually *better* (negative deficit),
  so the final merge is not what loses the race.
* The per-token sums reconcile the sign and order of the final beam difference (−0.73…−1.27 in the
  teacher-forced normalization); the exact normalization/merge reconciliation is limited by the
  open-vs-EOS beam bookkeeping (diagnostic).
* Same-L1 boundary competitors are only 7–11 % of the rows — most boundary beams have a different
  L1, but when the L1 matches the L2 deficit is unchanged.

## Judgment for the next target

**The same-L1 conditional L2 score** is the target worth testing (the largest and L1-independent
deficit), not the first-code score (0.5–1.5 nats, partially the L1 identity difference) and not a
cross-prefix cumulative re-ranking (the aggregation would only sum these per-token terms). #320
already found that training-graph signals do not rank the true L2 better, so any effective next
mechanism must change the model's conditional L2 scoring itself (a model-level intervention), not
the retrieval-graph statistics.

## Limits

Teacher-forced diagnostic scores; the true path is outside the original beam; the final-score
reconciliation is approximate; observational, no curvature-causal claim.

Artifacts: `ANALYSIS_323.json`, `analysis_323.py`.
