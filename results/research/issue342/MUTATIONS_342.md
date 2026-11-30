# Issue #342 — mutation record

| id | mutation | catching assertion (test file: test name) |
|---|---|---|
| M1 | the sign of the (d(A,B)+d(A,C))/2 term flipped | `tests/test_midpoint_mutation.py::test_sign_mutant_is_caught_by_the_known_answer` (production −3 vs mutant +3-ish) |
| M2 | the d(B,C)^2 coefficient 1/4 -> 1/2 | `test_quarter_mutant_is_caught_by_the_known_answer` |
| M3 | the Huber reduction mean -> sum | `test_sum_reduction_mutant_is_caught_by_the_known_answer` |
| M4 | the z-score normalization dropped (raw − mu) | `test_unnormalized_mutant_changes_the_prediction_scale` |
| M5 | the gradient cap removed (uncapped add) | `test_cap_mutant_is_caught_by_the_cap_property` |
| M6 | the near-zero native fallback removed (always scaled) | `tests/test_midpoint.py::test_gradient_cap_and_fallback` (the zero-native case must add nothing) |
