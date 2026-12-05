# Issue #706 run log

- Tree `stage2_RQ-VAE/TIGER_2018_graphffl_magnetic_rq` copied from
  `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; baseline Git SHA and
  per-file SHA-256 in `PROVENANCE.json`; only ARM_NAME + mechanism files differ.
- Mechanism: `model/magnetic.py` (q=0.25, sign phase, top-16 complex eigenvectors,
  exp_c, zero-init gate). Tests: 45 passed; 4-rank gloo smoke DDP_OK.
- Stage2: pending.
- Stage2 R0 `stage2_2f59b7cadac04f6090d60021c47ed0ec` crashed at epoch 501 with
  "Cannot center a constant distance matrix": `c_grad` became NaN at the first
  active graph weight because `exp_map` divided by `q*norm` on zero-norm rows.
  This is an implementation fault; fixed with a safe denominator, test added.
- Official Stage2 `stage2_4a5c05dcae4543b0921a17ee1076bef8`: 1000/1000, alpha
  final 0.5657051, c final 0.2960963; SID `55056a6b…`, collision 0.0857690,
  l1_hard_er 12.02861.
- Stage3 `Dec-06-2026_10-36-09`: 150/150, **2,328 / 24,772**
  (R@10 0.0939770709); alpha/c active; -26 vs S=2,354.
- Stage4 `audit_20261205T234512Z`: PASS, archive_ready=true; R2 373.
