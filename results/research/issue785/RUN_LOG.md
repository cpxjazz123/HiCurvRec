# Issue #785 run log — K_geo v11 diagnosis and implementation (no training)

**INFRA_MODE = FROZEN.** Issue text forbids Stage2 training, SID admission, Stage3, Stage4 and R2
upload; none was run. Only diagnosis, mechanism implementation, unit tests and a 4-rank smoke.

## Timeline (2026-12-07, +11:00)

| time | step | artifact |
|---|---|---|
| 10:52 | v11 tree copied file-by-file from the v10 tree | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq/` |
| 10:54 | v5/v10 score and transfer diagnosis, four logistic fits | `diagnose.py`, `FIT.log`, `FIT.json` |
| 10:59 | candidate maps scored by kernel marginals and target Procrustes | `evaluate_candidates.py`, `CANDIDATES.json` |
| 11:03 | cubic-logistic control | `evaluate_cubic.py`, `CUBIC.json` |
| 11:06 | red state before the target exists | `PYTEST_RED.log` (6 failed, 49 passed) |
| 11:08 | v11 target, identity and sidecar built; Procrustes vs v5 | `build_target.py`, `BUILD_TARGET.log`, `TARGET_COMPARE.json` |
| 11:12 | full suite green | `PYTEST.log` (55 passed) |
| 11:13 | provenance manifest | `provenance.py`, `PROVENANCE.log`, `PROVENANCE.json` |
| 11:14 | 4-rank gloo smoke | `DDP_SMOKE.log` |

## Diagnosis (first step)

`FIT.json` on the frozen #572 calibration (230,728 edges):

- Score composition correlation with the frozen transfer `y = ln K_v5/g`: v5 composition
  (unsigned `|c|`, local 0.2) `0.99979` Pearson / `1.0` Spearman; v10 composition (signed `c`,
  block 1.0) `0.99756` / `0.99248`. The signed term is v10's sign-disagreement source.
- Calibrated transfer: `min -4.51394`, `median -0.73463`, `max 0.50510`; neutral crossing at the
  `92.71` percentile. v10's `m(0)=0`, `tau=3` cannot represent it.
- Candidate comparison (`CANDIDATES.json`, `CUBIC.json`): every map that fixes the marginals
  (anchor/envelope/cubic logistic) produces a target Procrustes residual of `0.392–0.424`, i.e.
  not better than v10 (`0.385`); the least-squares affine transfer with the calibrated envelope
  gives `0.0634` with `mean 0.6712`, `q50 0.7466`, `0.0%` of edges >10% apart.

## v11 mechanism (second step)

`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq/geokernel_v11_wedge.py`:

```
z     = 2.0 s_abs + 0.5 s_global + 0.2 Σ_k (|c_k|/Σ|c|)(1 − r_k)
m(z)  = clip(-0.2781295757 + 0.2699537999 z, -4.5139379954, 0.5050986914)
g_eff = g · clip(‖c‖/‖c_ref‖, 0, 1)
K     = exp(g_eff · m(z))
```

No lookup table, no motif branch, no double-kernel product, no `+1` head; `‖c‖ = 0` or `g = 0`
returns exact ones and the target build is bit-identical to `GW.build_arrays`; `g_eff` makes the
kernel continuous at `c = 0` for both signs (`K(+c) = K(-c)` exactly).

Real target: `results/research/issue785/graphwedge_geokernel_v11_coords.npz`
sha256 `ecb222c6…`, content digest `8573a153…`, 9,913 valid nodes, kernel
`[0.16064, 1.16742]`, mean `0.67124`, enhanced `5.65%` / damped `94.35%`.
`TARGET_COMPARE.json`: Procrustes v11→v5 residual `0.0634` (scale `0.99799`) versus v10's
`0.38531` — 6.1× smaller.

## Verification

- `pytest`: **55 passed in 6.76 s** (17 v11 tests + the copied graphcoord/graphwedge/SVD suites).
  Red-before-green: 6 failed / 49 passed while the target and comparison did not exist yet.
- `model/*.py` byte-identical to `graphcoord/TIGER_2018_graphwedge_rq/model` and to
  `baseline/TIGER_2018_graphcoord_rq/model` (`PROVENANCE.json`: `model_diff: []`; unit test).
- 4-rank gloo smoke: **`DDP_OK world=4 loss=1.63077152 coord=0.00829349`**.
- No `_runs/*v11*`, no `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq/*/` run
  directory, no `results/stage3_T5Train/*v11*`.

## Forbidden operations (issue text)

Stage2, SID export/admission, Stage3, Stage4, R2: **not run**. No tuning of constants to any
recall number (none is produced); the constants are the documented least-squares derivation.
