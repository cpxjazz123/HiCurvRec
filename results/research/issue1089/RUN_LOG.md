# Issue #1089 run log

INFRA_MODE: `FROZEN`; implementation-only, no training.

| step | command | result |
|---|---|---|
| source copy | baseline -> `TIGER_2018_graphm4_v2_l3residual_rq` | 10 changed paths; model 4/4 equal |
| mechanism | v26 L1 0.05 + pure-manifold L3 residual 0.01 | no L3 additive bias |
| identity | `target_identity.json` | target/cal/graph SHA frozen |
| pytest | `python3.9 -m pytest .../tests -q` | **53 passed in 58.16s**, exit 0 |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4`, exit 0 |
| export load | `test_export_load_smoke` | PASS |
| model invariance | `BASELINE_MANIFEST.json` | `model_files_equal=true` |

No Stage2/SID/Stage3/Stage4/R2.
