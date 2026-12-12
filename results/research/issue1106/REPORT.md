# Issue #1106 report — 4D edge-weight design rejected

The proposed `K_ij=exp(-||c_i-c_j||_1); W'=W⊙K` is a pairwise edge-weight
structure variant.  It uses a 4D curvature vector but the same `W ⊙ K` family
permanently stopped by #1099 after 0/5 valid positives.  It is not a new
high-level hypothesis and would repeat the same L1-prefix failure path.

Decision: reject/close; do not create v42; terminate the 5/5 campaign.  No
Stage2/SID/Stage3/Stage4/R2 and no code change.
