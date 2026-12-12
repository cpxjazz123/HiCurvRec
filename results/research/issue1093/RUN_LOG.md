# Issue #1093 run log

INFRA_MODE: `FROZEN`; implementation-only, no training.

| step | command | result |
|---|---|---|
| source copy | k64 baseline -> `TIGER_2018_graphrecip_v38_twohop_rq` | 6 changed paths; model 4/4 equal |
| mechanism | gated W1/W2/W'/T_on | gamma=0.5, gain=0.1 |
| pytest | `python3.9 -m pytest .../tests -q` | **75 passed**, exit 0 |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4`, exit 0 |
| export load | `test_export_load_smoke` | PASS |
| model invariance | `BASELINE_MANIFEST.json` | `model_files_equal=true` |

No Stage2/SID/Stage3/Stage4/R2.
