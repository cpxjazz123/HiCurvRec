# Issue #406 - five-role readout on q2

- Candidate `TIGER_2018_graphrole5_rq` copied from local GraphCoord baseline.
- Role target: `results/research/issue386/role_targets.npz`,
  SHA-256 `77d4e78f...`, content digest `f649f18f...`, 5 columns in the fixed order.
- Mechanism: linear role head on the second-level hard quantized residual `q2`, Smooth-L1,
  `lambda_role=0.005`; coordinate head unchanged input with `lambda_coord=0.015`, same ramp.
- Role target coverage 0.999093; role head saved as `role_head.pth`/`role_head.json`;
  audit role loss 0.4384405.
- Stage2 run `stage2_01d73ac88d9e4ecba43b9c9f24142da9`, collision 0.039508.
- Stage3 `Dec-01-2026_23-24-22`: R@10 0.1027773292, R2 182, trace 0 mismatches.
- GraphCoord reference 0.1029388019: role head is 0.0001615 lower.
