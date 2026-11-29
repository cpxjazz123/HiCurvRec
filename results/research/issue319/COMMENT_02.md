## #319 — result: the pooled full-history aux input is a negative result

One arm (`stage2_a039929a…`) from #317's protocol with the aux input = masked mean of the encoder
vectors over the last ≤20 history items (single-item history reproduces the anchor exactly; tests
3/3). SID healthy: P 0.155619, N 0.007437, C 0.046866; occupancy 193/249/256.

| metric | pure prior | real head | permuted head |
|---|---|---|---|
| Top-1 | **0.238455** | 0.235629 | 0.236113 |
| Top-10 | **0.669223** | 0.662361 | 0.662522 |
| MRR | **0.374471** | 0.371397 | 0.371631 |

**real − permuted MRR = −0.000234 [−0.000486, +0.0000023] (lower bound not above zero → fails);
real − prior = −0.003074 [−0.003798, −0.002314] (fails).** Both pre-registered lower bounds are
below zero: the pooled history does not make the head history-sensitive; the conditional-L2 task
with the L1 given remains solvable from the prior, and the mean pooling adds nothing (it may wash
out the distributed signal). With #315–#318 this closes the "force the aux head to read history"
line: the objective, not the input width, is the limiting factor. The SID stays healthy; the new
SID's beam/R@10 is untested. A task-level redesign (prior-orthogonal residual, balanced negatives,
history-difference head) would be a new mechanism.
Evidence: `results/research/issue319/{EVAL_319.json,VERDICT.md,HISTORY_319.*,tests/}`.
