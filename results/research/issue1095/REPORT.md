# Issue #1095 report - edge-weight family stop review

Documentation-only family review.  The current pure-manifold curvature
edge-weight direction has no valid positive: v24 1,953, v25 2,028, v26 2,072,
v38 2,096, all below Phase 1 2,136.  v38's two-hop term was active but all
layers fell.  v36's 2,142 is a codebook-bias weak positive and is outside this
family; v37 is a paused L1-strength variant; m4-v1/v2 are negative.

Decision: stop the family; no parameter/structure variants.  No
Stage2/SID/Stage3/Stage4/R2 and no code changes.

Evidence: `FAMILY_REVIEW.md`; source verdicts linked there.
