# Issue #1091 report - recip v37 implementation

New tree `TIGER_2018_graphrecip_v37_l1low_rq` copied from the frozen recip
k64 baseline.  The only mechanism change is the v26 L1 prior strength:
0.1 -> 0.05.  The L3 additive bias remains 0.1 and the L3 residual is not used.

`model/*.py` is 4/4 byte-identical.  Candidate tests: **74 passed**; four-rank
gloo smoke `DDP_OK`; export-load passed.  No Stage2/SID/Stage3/Stage4/R2.
