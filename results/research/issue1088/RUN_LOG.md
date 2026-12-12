# Issue #1088 run log

INFRA_MODE: `FROZEN`; implementation-only, no training.

| step | command | result |
|---|---|---|
| source copy | baseline -> `TIGER_2018_graphm4_v2_l3bias005_rq` | 10 changed paths; model 4/4 equal |
| mechanism | v26 L1 + m4 L3 bias, `L3_BIAS_STRENGTH=0.05` | lambda3 only |
| identity | `target_identity.json` | target/cal/graph SHA frozen |
| pytest | `python3.9 -m pytest .../tests -q` | **57 passed in 107.00s**, exit 0 |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4`, exit 0 |
| export load | `test_export_load_smoke` | PASS |
| model invariance | `BASELINE_MANIFEST.json` | `model_files_equal=true` |

No Stage2/SID/Stage3/Stage4/R2.
