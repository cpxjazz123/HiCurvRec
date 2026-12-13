# Issue #1150 checks

- `python3.9 stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/offline_precheck.py`
  -> exit 0; status PASS; first non-absorbable 0.935578; 1024 ratio 0.903233;
  zero-mode 9.18e-19; L1 mismatches 0.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests -q`
  -> exit 0; **12 passed**; log `tests/pytest_v60.log`.
- No training command was started.
