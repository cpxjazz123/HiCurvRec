## Issue #382 — implementation and pre-Stage3 evidence

- Candidate `stage2_RQ-VAE/TIGER_2018_graphcoord2_rq`, copied from the archived GraphCoord tree; frozen 32-d target reused (`a386926a…`, digest `3b77e7b0…`).
- Final head on the public cumulative hard vector (`q1+q2+q3`), intermediate head on `z + stopgrad(q1+q2-z) = q1+q2` from the same public L1/L2 indices. No new assignment or Sinkhorn call.
- Weights: 0.015 final + 0.005 intermediate on the same 0→0.02 ramp from epoch 500; same validity mask and FP32 Huber delta=1.
- Both heads are in the existing optimizer; per-step head gradients are averaged across four ranks; both are saved after the final checkpoint with target/checkpoint state-dict/run binding.
- Tests: 34 passed (`tests/`, including `test_graphcoord2.py`: intermediate equals code sum, target-swap isolation, both head/encoder gradients, zero weight).
- Real-data module checks (`MODULE_CHECKS.json`): intermediate sum gap <1e-6, final/inter head and encoder gradients nonzero finite, swap isolation PASS, isolated rows zero, occupancy logged.
- Four-rank smoke: global batch 4096; Stage2 formal `stage2_6e43a121a25f4766bbd3024a924c4309` collision **0.036989**, occupancy **247/256/256**, max **231/209/97**, SID sha `c30dcaa5…`; both heads reload-verified (`HEADS_VERIFY.json` PASS).
- Stage3 quality gate: collision 0.0370 < 0.40, quant 0.104, rank 8.11 (diagnostic warnings); Stage3 running in the four-rank layout with global batch 4096.
