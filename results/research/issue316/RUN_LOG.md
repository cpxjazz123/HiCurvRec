# Issue #316 — RUN_LOG

## Freeze (2026-11-30)

* issue: #316; body sha (see ISSUE_BODY.md); one arm from #314's stop-gradient curvature protocol +
  a frozen log P_train(L2 | L1) bias added to the aux L2 logits (the head learns the residual).
* Prior (frozen before training): counts n(l1,l2) over the 2018 **train** transitions' targets
  (the frozen reference SID labels); Laplace smoothing alpha = 1.0 over the legal L2 set of each L1
  (the same [256,256] legal mask as #312/#314); log_prior = log((n+1)/(N_l1+legal_count)).
  Only the training split is used; the evaluation never sees it.
* Everything else frozen: native training, Sinkhorn cost, stop-gradient, samples/curvature weights,
  labels, head capacity, training config, evaluation protocol; control = #314 auxS
  `stage2_9d8d038e…`.

## Acceptance (frozen)

* Zero-residual recovers the training prior; the prior buffer is frozen (no gradient); the aux
  gradient to the encoder/codebook is zero; the head updates; the candidate mask is respected;
  no leakage (prior from train only).
* Main metric: the held-out real-vs-matched-permuted history conditional-L2 ranking gain (user-paired
  95 % CI) AND the real-vs-pure-prior MRR gain > 0. Report Top-K and NLL; P/N/C via #277 and the
  codebook occupancy vs #314.
* No Stage3; the new SID's beam/R@10 marked untested. Negative result if the gain does not exceed
  the prior or is insensitive to the real history.
