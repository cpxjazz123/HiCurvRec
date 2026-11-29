## #316 — result: the prior-residual objective is a negative result

One arm from #314's stop-gradient protocol with a frozen Laplace log P_train(L2|L1) bias (alpha=1,
train split only, sha `2b48b2e5…`); tests 4/4 (zero-residual recovers the prior, prior frozen,
encoder gradient zero, head updates, mask respected). SID healthy: P 0.154206, N 0.006983,
C 0.040718; occupancy 202/245/256 (consistent with #314).

| metric | pure prior | real head | permuted head |
|---|---|---|---|
| Top-1 | **0.238455** | 0.236154 | 0.235992 |
| Top-10 | **0.669223** | 0.662482 | 0.662361 |
| MRR | **0.374471** | 0.371635 | 0.371578 |

**real − permuted MRR = +0.0000566 [−0.000198, +0.000324] (n.s.); real − prior = −0.002836
[−0.003556, −0.002086] (significantly negative).** The residual head does not learn the history
signal; it slightly degrades the prior (6.3 % Top-1 predictions change under permutation, accuracy
unchanged). Per the acceptance rule this is a **negative result**: the prior shortcut is not
removed by biasing the logits. The SID stays healthy (stop-gradient), but the auxiliary probe does
not exceed the prior. The new SID's real beam/R@10 is untested (no Stage3). A prior-orthogonal
residual objective with hard negatives above the prior would be a new mechanism.
Evidence: `results/research/issue316/{EVAL_316.json,VERDICT.md,PRIOR_316.*,tests/}`.
