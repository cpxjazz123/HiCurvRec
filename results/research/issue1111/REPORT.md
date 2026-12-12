# Issue #1111 report - Ricci-Diffusion edge weights rejected

`A_ij=w_ij*exp(kappa_rel_ij)` is still `W ⊙ K`.  Replacing Forman with
Ollivier-Ricci, or adding a Ricci-flow iteration, changes the kernel/estimator
but not the edge-weight family permanently stopped by #1099 (0/5 valid
positives).  The issue's own white-box clause therefore applies.

Decision: reject; no v44 tree, implementation, calibration or training; no
Stage2/SID/Stage3/Stage4/R2.  The Ricci-Diffusion edge-weight direction is
terminated.
