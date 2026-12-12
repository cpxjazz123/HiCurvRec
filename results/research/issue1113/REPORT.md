# Issue #1113 report - Ricci-Transport construction rejected

v45 adds transport-plan edges via `A'=A+tau*T`.  Original edges are unchanged,
but the mechanism still builds a new graph adjacency and changes the diffusion
target.  #1112's terminal decision explicitly bans graph-construction variants
after #1105; the "non-W⊙K" label does not exempt it.  The design is rejected
without a tree, implementation, calibration or training.

No Stage2/SID/Stage3/Stage4/R2; no code change.
