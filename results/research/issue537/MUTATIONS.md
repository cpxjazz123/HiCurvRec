# Issue #537 mutations

| # | mutation | detector |
|---|---|---|
| A | `get_indices` misses `curvatures`/`cold_curvature=False` | `test_train_and_export_tokens_agree_and_differ_from_cold` |
| B | install the curvature map in the decoder instead of the encoder tail | PROVENANCE `model/layers.py`/decoder byte diff; `test_encoder_prefix_is_bitwise_the_euclidean_hidden_state` |
| C | skip the `bank.alpha` all_reduce/broadcast | four-rank smoke `curv_diff=0` |
| D | recalibrate or rescale `tau` after epoch 500 | `test_tau_calibration_is_one_and_frozen` |
| E | flip the curvature sign | `test_sign_probe_on_nonnegative_features` |
| F | leak the curved path into the cold phase | `test_construction_matches_linear_rng_stream_and_cold_path` plus smoke cold parity |
