# Issue #1148 checks

- `python3.9 stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/offline_precheck.py`
  -> exit 0; `offline_precheck.json` status PASS; L1 mismatches 0.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests/test_v60_shape.py -q`
  -> exit 0; **8 passed**; log `tests/pytest_v60.log`.
- `model/*.py` compared 4/4 byte-identical to the frozen baseline.
- No training command was started.
