## #317 — result: the matched-history contrast is a negative result

One arm (`stage2_55578f88…`) from #316's prior-residual CE (stop-gradient kept) + a pairwise
logistic contrast (temperature 1.0, coefficient 1.0; donors = same target L1 + history length,
different user, different target L2; 98.0 % train / 95.5 % held-out matched; missing donors
excluded from the contrast only). Tests 4/4 (contrast off reproduces the CE; disabling donors
changes the loss; encoder gradient zero; head updates). SID healthy: P 0.155256, N 0.007382,
C 0.044648; occupancy 190/244/256.

| metric | pure prior | real head | permuted head |
|---|---|---|---|
| Top-1 | **0.238455** | 0.236154 | 0.236194 |
| Top-10 | **0.669223** | 0.662240 | 0.662563 |
| MRR | **0.374471** | 0.371608 | 0.371708 |

**real − permuted MRR = −0.000100 [−0.000352, +0.000140] (n.s.); real − prior = −0.002863
[−0.003602, −0.002108] (significantly negative).** The contrast term does not make the head
history-sensitive (7.2 % Top-1 predictions change, accuracy unchanged) and the head stays below
the L1 prior. Negative result: the prior shortcut is not overcome by this contrast with the given
capacity/weights. The SID stays healthy (stop-gradient); the new SID's beam/R@10 is untested.
A stronger design (contrast-only objective, L1-balanced negatives, difference-head) would be a new
mechanism. Evidence: `results/research/issue317/{EVAL_317.json,VERDICT.md,DONORS_317.*,tests/}`.
