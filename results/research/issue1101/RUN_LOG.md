# Issue #1101 run log

Implementation fix only; no training.

| step | command | result |
|---|---|---|
| D1 guard test | v40 payload with 512 | `test_v40_l1_capacity_512_is_honoured_from_payload` |
| D2 payload | `stage2_layers.build_record` | top-level fields; synthetic record |
| pytest | candidate + `test_stage2_layers.py` | **72 passed in 8.54s** |
| DDP | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4` |
| model | `BASELINE_MANIFEST.json` | 4/4 equal |
