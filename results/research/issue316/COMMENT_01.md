## #316 — frozen; prior-residual aux objective with the stop-gradient

One arm from #314's protocol with a frozen log P_train(L2 | L1) bias on the aux logits (the head
learns the residual). Prior: Laplace alpha=1.0 over the legal L2 set, counts from the 2018 train
transitions' targets only (frozen before training, no evaluation leakage). Control = #314 auxS.
Pre-training checks: zero-residual recovers the prior, the prior buffer is frozen, the aux gradient
to encoder/codebook is zero, the head updates, the candidate mask is respected. Main metric: the
held-out real-vs-matched-permuted conditional-L2 ranking gain (user-paired CI) and the
real-vs-pure-prior MRR gain > 0; Top-K/NLL; P/N/C + occupancy. No Stage3; negative result if the
gain does not exceed the prior or ignores the real history.
