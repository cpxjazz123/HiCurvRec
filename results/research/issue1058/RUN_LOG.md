# Issue #1058 run log

## Commands and results

| command | result |
|---|---|
| `pytest <each>/tests/test_v24_edgeweight_<motif>.py -q` | 20 passed |
| `pytest <each>/tests/test_v24_zero_target_<motif>.py -q` | 5 passed |
| `pytest tests -q` in each v24 tree | m3 49, m4 46, ffl 44, wedge 44, recip 69 passed |
| `python scripts/v24_smoke.py` | CUDA OK on A100 for all five |
| `python -m torch.distributed.run --nproc_per_node=4 scripts/v24_smoke.py --ddp` | DDP_OK world=4 for all five |
| `stage2_trees()` | five v24 arms visible |
| model comparison | 20/20 byte-identical |
| target build | five ON identities; each digest differs from frozen |

No Stage2/SID/Stage3/Stage4 training or formal probe was launched.
