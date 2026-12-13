# Issue #1149 checks

- `python3.9 stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/offline_precheck.py`
  -> exit 1 (expected `INERT_READOUT`); clean run, no KeyError; absorbability
  0.096767 <0.10.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests/test_v60_shape.py -q`
  -> exit 0; **12 passed**; log `tests/pytest_v60.log`.
- `model/*.py` 4/4 byte-identical to euclidean_5motif reference.
- No training command was started.
