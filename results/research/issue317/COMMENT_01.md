## #317 — frozen; the matched-history contrastive aux term

One arm from #316 (prior-residual CE, stop-gradient) plus a pairwise logistic contrast
(temperature 1.0, coefficient 1.0): for the same true L2, the real history must give a higher
log-prob than a matched permuted history. Donors: same target L1 + history length, different user,
different target L2; seed 42; train/valid donors built separately; no cross-split; missing donors
excluded from the contrast only. Controls: #316 auxP and the pure L1 prior. Acceptance: contrast-off
reproduces #316; permuting the donor changes the aux loss; the encoder aux gradient stays zero; the
head updates; the held-out real-vs-permuted and real-vs-prior MRR gains with user CIs; Top-K/NLL/
coverage/P-N-C/occupancy. No Stage3; the new SID's beam/R@10 untested.
