# Issue #1088 report - m4-v2 implementation

New tree `TIGER_2018_graphm4_v2_l3bias005_rq` copied from the frozen m4
single-card baseline.  The only mechanism change from m4-v1 is the L3
neighbourhood bias strength: `lambda3=0.05`; the v26 L1 prior remains 0.1 and the
m4 target/calibration/graph are unchanged.

`model/*.py` is 4/4 byte-identical.  Candidate tests: **57 passed**; four-rank
gloo smoke `DDP_OK`; export-load smoke passed.  No Stage2/SID/Stage3/Stage4/R2.
