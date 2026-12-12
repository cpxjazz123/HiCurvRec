# Issue #1097 run log

Implementation fix only; no training.

| step | command | result |
|---|---|---|
| D1 patch | node curvature gate | `test_gate_uses_node_scalar_zero` |
| D2 patch | k64 target builder | `test_k64_construction_matches_phase1_target` |
| D3 patch | K diagonal zero | `test_kernel_diagonal_explicit_zero` |
| pytest | `python3.9 -m pytest .../tests -q` | **79 passed in 82.30s**, exit 0 |
| DDP | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4`, exit 0 |
| model | `BASELINE_MANIFEST.json` | 4/4 equal |
