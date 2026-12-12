# Issue #1096 run log

INFRA_MODE: `FROZEN`; implementation-only, no training.

| step | command | result |
|---|---|---|
| source copy | k64 baseline -> `TIGER_2018_graphrecip_v39_nodepot_rq` | 7 changed paths; model 4/4 equal |
| node scalar | CANP score from issue729 | mixed sign; finite |
| mechanism | K=exp(-(|c_i|+|c_j|)), W'=W o K | no two-hop/pairwise kernel |
| pytest | `python3.9 -m pytest .../tests -q` | **76 passed in 5.49s**, exit 0 |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4`, exit 0 |
| model state | `test_export_load_is_model_only` | PASS |
| model invariance | `BASELINE_MANIFEST.json` | `model_files_equal=true` |

No Stage2/SID/Stage3/Stage4/R2.
