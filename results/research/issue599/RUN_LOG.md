# Issue #599 run log — blocked on Stage2 collapse

Offline `curv_relgeo.py` tests pass (49/56 suites; scale, zero-curvature, gradient, DDP smoke).
Stage2 A attempts:
- `stage2_2e43d19bb4ad4dbcb0ebe3f9f2da97a3`: collision `0.999899`, raw_unique 1.
- `stage2_d24e67417c6a4713b831fc9428b1e510`: collision `0.998891`, raw_unique 1.
- `stage2_812e4134a44f414188b5cc209fe55ae4`: collision `0.997581`, raw_unique 1.
The codebook collapses after graph weight ramps in; SID quality gate `allow=false`. Stage2/3 were
not started for a collapsed SID. No positive/negative scientific verdict is claimed.

## Additional attempts (same diagnosis)
- `stage2_168acc86f4c9429f91efb911a75c53f7`: collision `0.996976`, raw_unique 1.
  Fixes tried: detached/clamped student block RMS and masked off-diagonal softmax normalization.
  The codebook still collapses after the graph ramp; no SID/Stage3 evidence.
- `stage2_d6cf1abbf61841519f4e27451c496000` (diagnostic raw teacher): collision `0.994356`; reverted to specified `coords` teacher. No Stage3.
