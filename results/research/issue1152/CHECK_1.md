# Issue #1152 checks

- `python3.9 stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/direction_precheck.py`
  -> exit 0; cos -0.518897, abs 0.518897 <0.9; non-absorbable PASS; P0 4.04e-20.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests -q`
  -> exit 0; **15 passed**; log `tests/pytest_v60.log`.
- `model/*.py` 4/4; frozen target SHA `f1ea4cc2...`; no training.
