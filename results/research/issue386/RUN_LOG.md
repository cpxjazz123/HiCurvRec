# Issue #386 — induced local-role supervision

- Candidate `stage2_RQ-VAE/TIGER_2018_graphrole_rq`, copied from the R2 163 GraphCoord source snapshot
  (trainer sha `184f9875…`), then extended with a 5-d role head.
- Target: induced counts of triangle vertex, P4 endpoint/interior, star center/leaf; log1p; per-degree-bucket
  (floor(log2 d)) column centering/standardization; zero-variance/single-row columns zero; isolated rows skipped.
  `role_targets.npz` sha `a1acd655…`, digest `33e9d8d6…`, 9,913 valid / 9 isolated.
- Final 32-d GraphCoord head + 5-d role head read the same public final hard-quantized vector; weights
  0.015/0.005 on the 0.02 ramp; Huber delta=1; no behaviour pairs.
- Stage2 `stage2_2855cfd6a9a644259f8b78ecf8857b47`: SID `88dc2b30…`, collision 0.023181, occupancy 253/256/256,
  max 124/182/73; both heads reload-verified PASS.
- Stage3 `Dec-01-2026_17-48-53`: test_R@10 **0.09498627482641692**, R@5 0.07633618601647021, trace rank_mismatches 0;
  R2 **167**.

The role target did not improve over GraphCoord (0.102939), #382 (0.101728) or #384 (0.096480); it is above
base (0.084491) and hop2diff (0.079525), below beh (0.103585). Recorded as a negative result.
