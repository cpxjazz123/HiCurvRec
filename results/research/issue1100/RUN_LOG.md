# Issue #1100 run log

INFRA_MODE: `FROZEN`; implementation-only, no training.

| step | command | result |
|---|---|---|
| source copy | k64 baseline -> `TIGER_2018_graphrecip_v40_l1cap_rq` | 3 changed paths; model 4/4 |
| config | L1 codebook 256 -> 512 | L2/L3 unchanged |
| target | identity/target hash | SHA/digest unchanged |
| pytest | `python3.9 -m pytest .../tests -q` | **69 passed in 188.88s** |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4` |
| model invariance | `BASELINE_MANIFEST.json` | `model_files_equal=true` |

No Stage2/SID/Stage3/Stage4/R2.
