# Issue #1093 report - recip v38 two-hop diffusion

New tree `TIGER_2018_graphrecip_v38_twohop_rq` copied from the frozen recip
k64 baseline.  Added `twohop_diffusion.py`: curvature-gated `W1`, `W2`, `W'`,
max-normalized, and rank-32 `T_on`; trainer target wiring uses `T_on` for all
codebook supervision.  gamma=0.5, gain=0.1, zero gate returns the Phase-1 target
bitwise.

`model/*.py` is 4/4 byte-identical.  Candidate tests: **75 passed**; four-rank
gloo smoke `DDP_OK`; export-load passed.  No Stage2/SID/Stage3/Stage4/R2.
