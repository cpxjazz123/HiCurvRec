# Issue #1089 report - m4 L3 residual implementation

New tree `TIGER_2018_graphm4_v2_l3residual_rq` copied from the frozen m4
baseline.  v26 L1 prior strength is 0.05; the L3 additive bias is removed and
replaced by the pure-manifold residual target `r=T_on-T_phase1` with
`0.01 * MSE(embed_code(L3 index), r)`.  The residual is training-only.

`model/*.py` is 4/4 byte-identical.  Candidate tests: **53 passed**; four-rank
gloo smoke `DDP_OK`; export-load passed.  No Stage2/SID/Stage3/Stage4/R2.
