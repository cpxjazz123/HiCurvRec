# Issue #317 — RUN_LOG

## Freeze (2026-11-30)

* issue: #317; body sha (see ISSUE_BODY.md); one arm from #316 (prior-residual CE, stop-gradient)
  + a pairwise contrastive term: for the same true L2 under the fixed prior and mask, the real
  history must give a higher log-prob than a matched permuted history; pairwise logistic loss with
  temperature **1.0**, coefficient **lambda_c = 1.0** (pre-registered here).
* Donor matching (training and diagnostics constructed separately): same target L1, same history
  length, different user, different target L2; fixed seed 42; no cross-split (train donors from
  train only; held-out donors from valid only); a sample without a donor is excluded from the
  contrast term only (the CE is unchanged), recorded.
* Everything else frozen: #316's CE, stop-gradient, native training, inputs, curvature weights,
  Sinkhorn cost, export.
* Controls: #316 auxP and the pure L1 prior.

## Acceptance (frozen)

* Contrast off reproduces the #316 loss/gradients; the donor permutation changes the aux loss;
  the encoder aux gradient stays zero; the head updates.
* Main: the held-out real-vs-permuted and real-vs-pure-prior MRR gains with user-paired 95 % CIs;
  Top-K, NLL, coverage, P/N/C, occupancy. The new SID's beam/R@10 untested; no Stage3.
