# Issue #317 — VERDICT

## Implementation and activation

* One arm `TIGER_2018_auxC2_rq` (`stage2_55578f88…`) from #316's prior-residual CE (stop-gradient
  kept) + a pairwise logistic contrast: for the same true L2, the real history must score it above
  a matched permuted history. Temperature 1.0, coefficient 1.0 (pre-registered); donors matched on
  target L1 + history length, different user, different target L2; train donors 129,184/131,837
  (98.0 %), held-out donors 23,645/24,772 (95.5 %); missing donors excluded from the contrast only.
* Tests 4/4: contrast off reproduces the CE term; disabling the donors changes the loss; the
  encoder aux gradient stays zero; the head updates.
* SID healthy: P 0.155256, N 0.007382, C 0.044648; occupancy L1 190 / L2 244 / L3 256.

## Probe result (held-out valid, true L1, legal boundary)

| metric | pure prior | real history head | permuted history head |
|---|---|---|---|
| Top-1 | **0.238455** | 0.236154 | 0.236194 |
| Top-3 | **0.413975** | 0.411150 | 0.411230 |
| Top-10 | **0.669223** | 0.662240 | 0.662563 |
| MRR | **0.374471** | 0.371608 | 0.371708 |
| mean rank | **9.426** | 9.834 | 9.836 |

* **real − permuted MRR = −0.000100**, 95 % CI [−0.000352, +0.000140] → not significant (point
  estimate slightly negative).
* **real − pure prior MRR = −0.002863**, CI [−0.003602, −0.002108] → significantly negative.
* 7.2 % of Top-1 predictions change under the permutation; the accuracy does not.

## Verdict (negative)

The contrastive objective does not make the auxiliary head history-sensitive: the real-vs-permuted
gain is null/negative and the head remains below the pure L1 prior. With the L1 condition given and
the head capacity/CE weight unchanged, the pairwise logistic term is too weak to overcome the prior
shortcut (and the head's output stays dominated by the L1 embedding). The SID stays healthy
(stop-gradient), but the auxiliary probe adds nothing.

## Untested / next

* The new SID's real beam/R@10 (no Stage3); #315's beam evidence remains the only decoding anchor.
* Falsifiable next idea: make the contrast *the only* aux objective (or scale it above the CE) and
  remove the L1-only shortcut (per-L1-balanced negatives); or supervise a **difference** head
  operating on the real-minus-permuted representation. These are new mechanisms.

Artifacts: `DONORS_317_train.npz`, `DONORS_317.json`, `patch_k317.py`, `eval_317.py`,
`tests/test_contrast_317.py`, `EVAL_317.json`; the SID metrics record in
`results/stage2_RQ-VAE/TIGER_2018_auxC2_rq/stage2_metrics/`.
