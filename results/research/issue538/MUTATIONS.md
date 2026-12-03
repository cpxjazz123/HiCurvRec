# Issue #538 mutations

| # | mutation | detector |
|---|---|---|
| A | remove the energy rescaling (`z = b + u_curv`) | `test_energy_is_conserved_and_radius_is_bounded` |
| B | replace per-sample `s_i` with a fixed `tau` (the #537 defect) | same test (radius rms and norm equality fail) |
| C | forget to bind `saved_curvatures` into the checkpoint | `test_checkpoint_reload_reproduces_the_warm_export` |
| D | pass `cold_curvature=False` in the cold phase | `test_cold_and_zero_curvature_are_the_exact_linear_path` |
| E | skip the `bank.alpha` all_reduce/broadcast | four-rank smoke `curv_diff=0` |
| F | flip the curvature sign | `test_sign_probe_and_nonzero_direction` |
