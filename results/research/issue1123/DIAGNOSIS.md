# Issue #1123 diagnosis - v50 negative to active component means

## Observation

v50 (#1122) finished with full 1,643 and L1 8,153 versus Phase 1 2,136 / 11,604.
Its active target used top-64 nonzero modes; zero modes remained in `H_t` with
unit weight but were not active target columns.

## Competing explanations

| id | explanation | status | evidence |
|---|---|---|---|
| H1 | v49 selected zero modes; v50 removed degeneracy at the operator level | SUPPORTED | #1120, #1121 |
| H2 | v50 nonzero filtering alone is insufficient; component means must be active | SUPPORTED for mechanism design; behavior UNTESTED | #1122 negative + this active-mean target |
| H3 | component-wise heat differs materially from global heat | SUPPORTED by construction; behavior UNTESTED | this target, 235 components |
| H4 | v51 improves Stage3 full/L1 | UNTESTED | first-stage issue forbids training |

## Causal change

1. Split the fixed graph into 235 weak components.
2. Keep an explicit active `mu_C` for every component.
3. Replace global heat with `exp(-t L_C)` inside each component.
4. Mix with `beta_C = kappa_C/(1+kappa_C)`; components with no positive
   curvature mass (223) get `beta=0 => mu_C`, not zero.
5. Keep the Phase 1 standardization and zero-curvature gate bitwise.

## Six admission questions (for a later training issue)

1. **Problem:** v50 lost L1/full because component means were not active.
2. **Evidence:** v50 full 1,643/L1 8,153; no active zero-mode columns.
3. **Mechanism:** v51 makes `mu_C` active and filters only within-component heat.
4. **Difference:** no global top-64; no dropped zero modes; `beta=0` is mean identity.
5. **Metric for this stage:** 235 components, beta range, PSD per component,
   `beta=0` mean identity, zero gate bitwise, target SHA, 70 tests.
6. **If training is negative:** test component-wise spectral/layer-specific target;
   do not tune beta/t/gain.

## Boundary

No Stage2/SID/Stage3/Stage4/R2/training was run.
