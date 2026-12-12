# Issue #1123b implementation

## D1-D4 fixes

| defect | fix |
|---|---|
| D1 uniform `mu_C` is not zero mode | use `v_C=D^{1/2}1/sqrt(V_C)`, `P0=v v^T`; no uniform mean |
| D2 `beta=0` collapsed rows | `beta=0` returns Phase 1 `Z_C` bitwise |
| D3 per-component kappa=0 | `beta_C=0` identity; global kappa=0 still Phase 1 gate |
| D4 stale identity / missing target evidence | removed tree `target_identity.json`; committed target identity + deterministic build script |

## Production path

`stage2_RQ-VAE/TIGER_2018_graphrecip_v51b_zeromode_rq/zeromode_heat.py`

- `_zero_mode_matrix(a)` builds `P0=v v^T` from induced degrees.
- `compose_target(...)`: `(1-beta)Z + beta H_t Z`; no uniform mean.
- `build_target(...)`: 235 components, per-component `L_C`, `beta_C`, global
  `t`, Phase 1 standardization, recorded `P0` errors.
- `train_rqvae.py` points to `results/research/issue1123b/target/...`.

## Regression

`test_old_uniform_mean_formula_fails_regression` explicitly constructs the old
`(1-beta)*mean(z)+beta*h` formula and asserts it violates `P0` on the selected
component; the new implementation satisfies the same test. The old formula is
therefore not accepted by the new invariant.
