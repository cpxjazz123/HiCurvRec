# Issue #1058 run log — recip pilot

## Commands and results

| command | result |
|---|---|
| `pytest tests -q` in the recip pilot | 69 passed (one NumPy deprecation warning) |
| `pytest tests/test_v24_edgeweight_graphrecip.py -q` | included; core invariants and gradcheck |
| `pytest tests/test_v24_zero_target_recip.py -q` | included; zero-curvature target is bitwise Phase 1 |
| `python scripts/v24_smoke.py` | CUDA OK on A100 |
| `python -m torch.distributed.run --nproc_per_node=4 scripts/v24_smoke.py --ddp` | DDP_OK world=4 |
| `stage2_trees()` | one v24 pilot arm visible |
| model comparison | 4/4 byte-identical |
| target build | ON identity; digest differs from frozen |

No Stage2/SID/Stage3/Stage4 training or formal probe was launched.
