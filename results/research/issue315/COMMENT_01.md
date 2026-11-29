## #315 — frozen; the aux-head prior test (A) and the Stage3 real-vs-permuted-L2 test (B)

Read-only. (A) The #312/#314 aux heads on the held-out valid pairs, given the true L1 and the legal
boundary: the head's L2 ranking with the real history representation vs a within-stratum permuted
representation (target L1 × history length × support; seed 42) vs the training P(L2 | L1) frequency
baseline; the published Top-1 0.23102697 is reproduced first. (B) The dcb and LH Stage3 checkpoints:
the archived predictions are reproduced, then the same decode with a matched permuted input (donor
in the same target-L1 × history-length stratum, same test split) to compare the conditional L2
retention; the permutation numbers are separate and never counted in R@10. No training, no Stage3,
no model/SID/Sinkhorn changes.
