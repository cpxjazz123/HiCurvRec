# Issue #1161 audit - v61 Stage-2 mechanism implementation

## Scope

Implemented `TIGER_2018_graphrecip_v61_l3diff_rq` as a copy of the frozen
`euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq` tree. No Stage2, SID,
Stage3, Stage4, R2, training, or evaluation was run.

## Mechanism audit

| requirement | implementation |
|---|---|
| curvature is `F_orth`, not raw F | `v61_l3diff.forman_orth`: `F=4-di-dj+3T`, then subtract the degree-pair stratum mean |
| weighted graph | `w_e=exp(-eta*|kappa_e|)`, mean-normalized, constant weights forced to 1 |
| `eta` closed form | `1/mean(|kappa|)`, or 0 when mean is zero; constant-curvature weights collapse to 1 |
| degree gate | `degree_confound` raises above `|rho| > 0.3`; measured `0.294040` on the reciprocal graph |
| normalized Laplacian | `L=I-D^-1/2 W D^-1/2` |
| spectral time | `t=1/lambda_max(L(0))`, fixed `eigsh(..., k=1, which='LM', tol=1e-10)` |
| heat kernel | fixed Chebyshev `K=64`; compared with `scipy.linalg.expm` on the reciprocal graph's 1,456-node largest component, max error `<=1e-10` |
| target | `T_kappa=T0+(H_t(kappa)-H_t(0))T0`; invalid rows zeroed |
| L1/L2 freeze | `v61_wiring.frozen_prefix` uses the frozen Phase-1 encoder and both frozen levels; only the L3 residual/encoder/decoder/head are trainable |
| G1 | `v61_export.assert_frozen_l12` and `run_g1_check` reject any col1/col2 mismatch |
| model files | `model/*.py` 4/4 byte-identical to baseline; test enforces it |

## Target evidence

`results/research/issue1161/target/target_identity.json`:

- edges `3,578`, reciprocal graph; largest component `1,456`;
- `eta=0.7120894225`, `degree_rho=0.2940402070`;
- `t=0.5000000000`, `K=64`, tolerance `1e-10`;
- `T0_sha256=bc09e02f...`, `T_kappa_sha256=befa200b...`;
- zero-flow target `/npz` is false for the active path; the zero-flow tests cover `eta=0`, all-zero, and all-constant curvature.

The local target `.npz` is not committed (repository binary rule); the identity
and build script are committed so it can be rebuilt.

## Verification

- `76 passed` in the candidate test suite.
- `test_heat_apply_matches_scipy_expm_on_largest_1456_component` passes at `<=1e-10`.
- zero-flow tests pass with `array_equal`.
- G1 unit and repository-checker tests pass.
- `model/*.py` hash test passes.
