# Issue #534 mutations

| # | mutation | detector |
|---|---|---|
| A | skip `GyroLinear` and regress the raw codes (the #532 defect) | `test_gyro_loss_reaches_head_bias_and_alpha`; smoke `HEAD_MOVED=True` |
| B | keep `cold_curvature=True` in the warm phase | `test_cold_start_does_not_touch_alpha`; smoke `CURV_MOVED=True` |
| C | omit the `bank.alpha` all_reduce/broadcast | four-rank smoke `curv_diff=0` |
| D | recalibrate or rescale `tau` after epoch 500 | `test_tau_calibration_sets_rms_one_and_freezes` |
| E | drop the c=0 Taylor branch (divide by zero) | `test_cold_is_exactly_linear_and_zero_curvature_matches` |
| F | reintroduce a prefix supervision term | `CONTRACT.md` / trainer source check; audit has no prefix branch |
