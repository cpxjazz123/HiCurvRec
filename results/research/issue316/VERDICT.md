# Issue #316 — VERDICT

## Implementation and activation

* One prior-residual arm `TIGER_2018_auxP_rq` (`stage2_b7080349…`) from #314's stop-gradient
  protocol; the aux L2 logits carry the frozen Laplace log P_train(L2 | L1) bias (alpha = 1.0 over
  the legal set; the prior from the train split only, sha `2b48b2e5…`); the head learns the
  residual. Tests 4/4: a zero-residual head reproduces the prior ranking; the prior buffer is
  frozen; the aux gradient to encoder/codebook is zero; the head updates; the mask is respected.
* SID healthy: P 0.154206, N 0.006983, C 0.040718; occupancy L1 202 / L2 245 / L3 256 — consistent
  with #314 (no collapse).

## Probe result (held-out valid, true L1, legal boundary)

| metric | pure prior | real history head | permuted history head |
|---|---|---|---|
| Top-1 | **0.238455** | 0.236154 | 0.235992 |
| Top-3 | 0.413975 | 0.412038 | 0.411836 |
| Top-10 | **0.669223** | 0.662482 | 0.662361 |
| MRR | **0.374471** | 0.371635 | 0.371578 |
| mean rank | **9.426** | 9.832 | 9.836 |

* **real − permuted MRR gain = +0.0000566**, 95 % CI [−0.000198, +0.000324] → **not significant**;
  the real history still does not move the auxiliary head (6.3 % of Top-1 predictions change, the
  accuracy does not).
* **real − pure prior MRR gain = −0.002836**, CI [−0.003556, −0.002086] → **significantly negative**:
  the residual head degrades the prior slightly instead of adding history information.

## Verdict (negative, per the acceptance rule)

The prior-residual objective does **not** unlock the history signal: the gain does not exceed the
prior (it is below it) and the real-vs-permuted difference remains null. The L1-prior shortcut is
not removed by adding the prior as a bias; the head's residual is near-zero/harmful. The SID stays
healthy (stop-gradient), but the auxiliary probe is a negative result.

## What remains untested

* The new SID's real Stage3 beam/R@10 (no Stage3); #315's beam evidence only motivates the design.
* Whether a *different* objective (e.g., prior-orthogonalised residuals, hard negatives above the
  prior, or an L2-only loss on history-sensitive subsets) could learn the history — a new mechanism,
  not this Issue.

Artifacts: `PRIOR_316.npz/.json`, `patch_k316.py`, `eval_316.py`, `tests/test_prior_316.py`,
`EVAL_316.json`; the SID metrics record in `results/stage2_RQ-VAE/TIGER_2018_auxP_rq/stage2_metrics/`.
