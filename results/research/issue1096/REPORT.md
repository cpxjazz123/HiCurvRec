# Issue #1096 report - recip v39 node curvature potential

New tree `TIGER_2018_graphrecip_v39_nodepot_rq` copied from the frozen recip
k64 baseline.  Added `nodepot_edgeweight.py`: per-node CANP curvature score
from issue729, K=exp(-(|c_i|+|c_j|)), W'=W o K, max-normalized, rank-32 T_on;
trainer target wiring uses T_on.  No pairwise kernel, two-hop, L1 prior, L3
bias, or residual.

`model/*.py` 4/4 byte-identical.  Candidate tests: **76 passed**; four-rank
gloo smoke `DDP_OK`.  No Stage2/SID/Stage3/Stage4/R2.
