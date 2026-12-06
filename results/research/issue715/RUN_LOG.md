# Issue #715 run log

- Mode: `FROZEN` (issue asks for a mechanism fix, not infrastructure).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_v2_rq`, copied
  from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` at
  `7db15627a9668e677cd4ef71f888eee66b6f0a10`.
- Diagnosis: #710's `c_grad` was nonzero only for the first batch at c=0,
  then exactly zero because the distance/loss detached `c`. #710 Stage3 is
  not evidence about signed curvature.
- Mechanism: `c=0.5*tanh(theta)`, `theta0=atanh(-0.1/0.5)`, Huber on
  `d_c^2`, explicit bitwise `c=0` control, every-epoch `c_grad` and branch
  counts, fail-closed after 5 zero-gradient active epochs.
- Infra snapshot at start: `infra_snapshot_start.json` (242 files).
- Tests: pending.
- Tests: `20 passed` for the v2 geodesic/mutation/wiring suites
  (`logs/tests_v2_rerun.log`); `52 passed` for all candidate tests
  (`logs/tests_all.log`).
- DDP smoke: `DDP_OK world=4 loss=3.18736696 coord=1.53181255 c=-0.099519`
  (`logs/ddp_smoke_v2.log`), negative branch active and c moved.
- Next: real-entry admission + official Stage2.
- Stage2 official `stage2_845268a3e2e749958b4f7bb1bc067771`: completed,
  1000/1000, 4 ranks, exit 0; c -0.1 → **+0.0864860**, `c_grad` nonzero
  on every active epoch (`c_grad_zero_active_epochs=0`), negative branch 888
  calls (epochs 501–574), positive 5112, zero 0.
- SID `53c919c9…`, L3 collision 0.0546261, `l1_hard_er` 7.16761,
  occupancy 196/231/256; quant error 0.5666 and effective rank 3.91 (diagnostic
  warning only).
- Canonical metric record: `results/stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_v2_rq/stage2_metrics/53c919c9….json`.
- Stage3 launched (150 epochs, beam 20, 4 ranks); pending.
