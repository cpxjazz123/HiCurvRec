# Issue #1104 run log

INFRA_MODE: `FROZEN`; implementation-only, no training.

| step | command | result |
|---|---|---|
| source copy | k64 baseline -> `TIGER_2018_graphrecip_v41_uniongraph_rq` | 3 changed paths; model 4/4 |
| graph | A_union=B+B^T | 230,728 edges; reciprocal 7,156 |
| target | k64 build on A_union | digest `2d785ec6...`; differs from Phase1 |
| pytest | `python3.9 -m pytest .../tests -q` | **68 passed in 180.28s** |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4` |
| model | `BASELINE_MANIFEST.json` | 4/4 equal |

No Stage2/SID/Stage3/Stage4/R2.
