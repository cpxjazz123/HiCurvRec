# Issue #1053 gate contract (frozen before implementation)

**Status:** frozen 2026-12-11. `INFRA_MODE = FROZEN`. No training.

## 1. Purpose

Decide whether the v23 curvature kernel may be applied to a motif target. The
gate is a *precondition*, not a mechanism: it never computes a kernel weight and
never modifies a target. The OFF path must be the pure Euclidean path bitwise.

## 2. Inputs and outputs

### `signals(target, calibration, *, gain)`

| input | shape / dtype | requirements |
|---|---|---|
| `target["coords"]` | `(n, d)` float64 | finite; at least one valid row |
| `target["valid"]` | `(n,)` bool | same length as `coords` |
| `calibration["curvatures"]` | `(4,)` float64 | finite |
| `gain` | scalar float64 | `>= 0` |

Output dict fields: `n_valid`, `coverage`, `condition_number`,
`effective_rank`, `top_k_energy` for k ∈ {1,2,4,8,16,30,32}, `curvature_norm`,
`negative_mass`, `alpha_asymmetry`, `anisotropy`, `w_score_transition`,
`signed_local_gate`, `effective_abs_weight`, `effective_norm_weight`,
`effective_local_weight`, `gain`, `finite`.

### `should_activate(signals, *, mechanism_wired, graph_regime_probe_passed)`

Output: `{"schema", "activate": bool, "reason": str, "checks": dict}`.
`activate=True` only when every check passes. The first failing check names the
reason. Defaults are `mechanism_wired=False`, `graph_regime_probe_passed=False`,
so the default decision is OFF.

### `off_target(frozen_target, *, expected_sha256=None)`

Returns the frozen NPZ arrays as a dict. If `expected_sha256` is supplied and the
input is a path, the file hash is verified first. No arithmetic is performed.

## 3. Formulas

Let `X = coords[valid]` and `s = svd(X)`; `λ = s²`.

- `coverage = mean(valid)`
- `condition_number = s_max / s_min`
- `effective_rank = (Σλ)² / Σλ²`
- `top_k_energy = Σ_{i≤k} λ_i / Σλ`
- `negative_mass = Σ max(-c_i, 0) / (Σ |c_i| + 1e-30)`
- `rho = negative_mass / 0.14184212840073654`
- `alpha = clip(rho * exp(-(rho - 1)²), 0, 1)`
- `anisotropy = std(|c|) / mean(|c|)` (0 if mean ≤ 0)
- `w = clip((anisotropy - 0.265) / 0.02, 0, 1)`
- `gate = 1 - exp(-max(rho - 1, 0)²)`
- `effective_abs_weight = 2 * (1 - gate) * (1 - w)`
- `effective_norm_weight = 0.5`
- `effective_local_weight = (1 - w) * (0.2 + 0.8 * gate) + w`

Decision:

```
activate = mechanism_wired
           AND graph_regime_probe_passed
           AND finite
           AND curvature_norm >= 1e-12
           AND gain >= 1e-12
           AND coverage >= 0.50
           AND condition_number <= 1.30
           AND effective_rank >= 30.0
```

## 4. Threshold provenance

| threshold | value | source |
|---|---:|---|
| `CONDITION_NUMBER_MAX` | 1.30 | lies in the observed target-condition gap 1.1809 (m3) / 1.3638 (recip); structural isotropy criterion, not a test hit |
| `COVERAGE_MIN` | 0.50 | majority-support requirement; natural, not tuned |
| `EFFECTIVE_RANK_MIN` | 30.0 | 94% of rank 32; all five archived targets pass, so it is a sanity floor, not a selector |
| `CURVATURE_NORM_MIN` | 1e-12 | zero-curvature calibration must be OFF |
| `GAIN_MIN` | 1e-12 | zero-gain kernel must be OFF |

The five-motif sample is too small to validate any threshold. The gate is
fail-closed and the design document labels the target-condition rule as a
candidate, not a validated safety guarantee.

## 5. Boundary conditions

| condition | behavior |
|---|---|
| empty `valid` | raise `ValueError` |
| zero spectral energy | raise `ValueError` |
| non-finite coords/curvatures | raise `ValueError` |
| `s_min == 0` | condition number is `inf`; `should_activate` returns `condition_number_above_max` (unless the caller supplies a finite signal dict) |
| zero curvature | OFF `zero_curvature` |
| zero gain | OFF `zero_gain` |
| kernel not wired | OFF `mechanism_not_wired` |
| graph-regime probe not passed | OFF `graph_regime_probe_not_passed` |

## 6. OFF / ON semantics

**OFF.** The trainer must call the frozen Phase 1 target builder/loss directly.
`K ≡ 1` structurally: the kernel function is not called, and no `* 1.0` or
`+ 0.0` is used to fake it. `off_target` returns the archived arrays and
`content_digest` verbatim. The OFF target is the Phase 1 target, not a rebuilt
approximation.

**ON.** The kernel is wired, its `g>0` target is used, and the graph-regime
probe has passed. Only then may a result be described as a v23 gain.

## 7. Paper / official implementation comparison

There is no paper counterpart for this gate; it is a new safety device specific
to the v23 line. The kernel formulas are taken from the archived v23 modules
(`geokernel_v23_*`, `geokernel_v22_wedge`, `geokernel_v20_m4`). The gate does not
change those formulas.

| module | archived source | gate use |
|---|---|---|
| v23 branch constants | `geokernel_v23_m3.py` (and siblings) | `alpha`, `w`, `gate`, effective weights |
| v23 kernel | same | not called by the gate |
| OFF target | Phase 1 frozen NPZ | returned bitwise |

## 8. Verification plan

| check | evidence |
|---|---|
| OFF bitwise for all five | `tests/test_gate.py::test_off_target_bitwise_all_five` |
| OFF identity/digest | `tests/test_gate.py::test_off_identity_records_archived_digest` |
| known-answer signals | `tests/test_gate.py::test_signals_known_answer` |
| independent reference | `tests/test_gate.py::test_signals_match_independent_reference` |
| decision truth table | `tests/test_gate.py::test_should_activate_truth_table` |
| real five OFF/ON table | `tests/test_gate.py::test_real_five_off_on_table` |
| no motif names | `tests/test_gate.py::test_no_motif_names_in_gate_source` |
| 5 mutations | `tests/test_gate.py::test_mutation_*`, `MUTATIONS.md` |
| model 20/20 | `model_zero_diff.json` |
