# Issue #396 - finite zero/coincident gradients

- Fixed `expmap0`: divisor clamped in its actual branch, zero limit returns analytic scale.
- Fixed `poincare_distance_squared`: exact acosh branch away from zero, stable quadratic limit at coincidence; Huber uses squared distance in the quadratic region.
- Tests: `tests/test_hyperbolic.py` 13 passed; full candidate suite 41 passed.
- Real one-epoch four-rank smoke loss finite: loss=0.00052026.
- Formal #394/R2 169 remains the pre-fix version; no retrain, budget preserved.
- trainer sha: 26704766b762d309e1a26ce5ca558d83a7cc3c18c8d15e067f43c44dc56ef5f7
- graphcoord sha: 43ae9ff90e3a82446c5de468cdbe0d4833c9a5122d89e2ccfee82114aa19d6f9
