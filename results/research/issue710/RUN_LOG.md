# Issue #710 run log

- Tree `stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_rq` copied from
  `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`; provenance in
  `PROVENANCE.json`.
- Mechanism: `model/geodesic.py`; c=0 branch bitwise baseline + straight-through
  curvature derivative; spherical/hyperbolic geodesic distance.
- Tests: 44 passed; 4-rank gloo DDP_OK with c moved to 0.0005.
- Stage2: pending.
- Stage2 official `stage2_46454e760b994e9895366ad28236ea7d`: 1000/1000; c final
  0.0002631575 (positive branch 1,499; zero 1,501), c gradient zero after first
  active epoch; SID `9a76402e…`, collision 0.0486797, l1_hard_er 15.30758.
- Stage3 `Dec-06-2026_11-02-24`: 150/150, **2,105 / 24,772**
  (R@10 0.0849749717); -57 vs S=2,162, -27 vs baseline 2,132.
- Stage4 `audit_20261206T001105Z`: PASS; R2 374.
- Verdict: c≈0 negative branch; H1 refuted, H0 supported.
