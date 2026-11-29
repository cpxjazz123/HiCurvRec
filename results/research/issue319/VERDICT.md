# Issue #319 — VERDICT

## Implementation and activation

* One arm `TIGER_2018_auxH_rq` (`stage2_a039929a…`) from #317's protocol; the aux input is now the
  masked mean of the encoder vectors over the **last ≤20 history items** (the decoder's cap and
  direction; padding excluded; no target/future; a single-item history reproduces the anchor
  exactly). Stop-gradient on the whole path; the fixed L1 prior, head, legal candidates, curvature
  weights and matched-history contrast are unchanged.
* Tests 3/3: single-item pooling reproduces the anchor; replacing an earlier item changes the
  pooled input; the encoder aux gradient is zero while the head updates.
* SID healthy: P 0.155619, N 0.007437, C 0.046866; occupancy L1 193 / L2 249 / L3 256.

## Probe result (held-out valid, true L1, legal boundary)

| metric | pure prior | real history head | permuted history head |
|---|---|---|---|
| Top-1 | **0.238455** | 0.235629 | 0.236113 |
| Top-3 | **0.413975** | 0.411715 | 0.411392 |
| Top-10 | **0.669223** | 0.662361 | 0.662522 |
| MRR | **0.374471** | 0.371397 | 0.371631 |
| mean rank | **9.426** | 9.834 | 9.834 |

* **real − permuted MRR = −0.000234**, 95 % CI [−0.000486, +0.0000023] → the lower bound is not
  above zero (**fails the pre-registered criterion**; the point estimate is slightly negative).
* **real − pure prior MRR = −0.003074**, CI [−0.003798, −0.002314] → also fails.
* 6.3 % of Top-1 predictions change under the permutation; the accuracy does not.

## Verdict (negative)

Widening the auxiliary input to the pooled full history does not make the head history-sensitive:
both acceptance lower bounds are below zero. The conditional-L2 task with the L1 given remains
solvable from the L1 prior, and the pooled-mean representation does not add usable signal (the
mean may also wash out the distributed per-position information seen in #318). Together with
#315–#318 this closes the "force the aux head to read history" line: the objective, not the input
width, is the limiting factor.

## Untested / next

* The new SID's real beam/R@10 (no Stage3); #318's beam evidence remains design-only.
* A falsifiable next idea would have to change the *task*, not just the input: e.g., a
  prior-orthogonal residual objective with per-L1 balanced negatives, or a history-difference head
  predicting the change caused by the history swap — both are new mechanisms.

Artifacts: `HISTORY_319.npz/.json`, `patch_k319.py`, `eval_319.py`, `tests/test_history_319.py`,
`EVAL_319.json`; the SID metrics record in `results/stage2_RQ-VAE/TIGER_2018_auxH_rq/stage2_metrics/`.
