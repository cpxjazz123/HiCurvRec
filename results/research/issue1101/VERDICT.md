# Issue #1101 verdict - COMPLETED

| defect | fix | evidence | status |
|---|---|---|---|
| D1 guard default K=256 | v40 payload carries `l1_codebook_size=512`; 512 guard test | `test_v40_l1_capacity_512_is_honoured_from_payload` | PASS |
| D2 SID payload missing top-level fields | `stage2_layers.build_record` writes l1_codebook_size/l1_collision/l1_unique | `test_stage2_layers.py`; `STAGE2_METRICS_FIX.json` | PASS |
| candidate tests | 72 passed | `pytest_candidate.log` | PASS |
| DDP gloo | `DDP_OK world=4` | `ddp_smoke.log` | PASS |
| model 4/4 | true | `BASELINE_MANIFEST.json` | PASS |
| no training/Stage2... | none | run log | PASS |

The v40 structure (L1=512) is unchanged; the guard now receives the correct
capacity explicitly.
