# Issue #820 contract (Part 1: mechanism + target; training forbidden)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq`.
Baseline HEAD: recorded in `PROVENANCE.json` (`head_sha`).
Issue body sha256: recorded in `RUN_LOG.md`.
Infra mode: **FROZEN** — the issue authorizes mechanism implementation and target
construction only; no Stage2/3/4, SID export/admission or R2.

## Kernel specification (same zero-hand-tuned v18 as #815/#818, directed FFL input)

For directed FFL edge-block distances `b_k` (from the frozen `issue600` calibration),
frozen block scales `s_k`, curvatures `c`, gain `g`:

- `rho = negmass/A_ref`, `A_ref = 0.14184212840073654`, `negmass = Σ(-c)_+ / Σ|c|`
- `alpha = clip(rho·exp(-(rho-1)^2), 0, 1)`
- `gate = 1 - exp(-max(rho-1,0)^2)`
- `abs_weight = 2(1-gate)`; `norm_weight = 0.5` (constant); `local_weight = 0.2 + 0.8·gate`
- signed local block weights `c/Σ|c|`
- `z = abs_weight·s_abs + norm_weight·s_global + local_weight·s_local`
- `amp_bal = (1-gate)·f_bal(z-q50) + gate·tanh(z)`, `f_bal = cap·u/(cap+|u|)`,
  `u = (z-q50)/robust_scale(z-q50)`, `cap = 0.40509366091111926/g`
- `m = (1-alpha)·amp_bal + alpha·clip(-0.2781295756934051 + 0.26995379986688933·z,
  -4.513937995365573, 0.505098691380538)`
- `K = exp(g_eff·m)`, `g_eff = g·clip(‖c‖/‖c_ref‖, 0, 1)`

Directed construction (same as #773/#774): `w = ffl_adjacency(forward)` (asymmetric,
71,310 directed edges); reweight in stored CSR order without `sort_indices`; do **not**
symmetrise; row-degree normalise, `S = D^{-1/2} w`, `G = S + 0.5 S²`, self-loops removed;
`raw = truncated_svd(G, 32)` with stable degenerate-subspace canonicalisation;
standardise on `degree > 0` (6,883 valid nodes).

For the all-positive FFL curvatures `c = [0.6000, 0.3752, 0.6018, 0.2942]`:
`rho = 0`, `alpha = 0`, `gate = 0`, so the kernel is the v13 balanced branch
`exp(g·f_bal(z-q50))` with `cap = 2.0456`. The same function on the mixed-sign
reciprocal calibration returns the v9 `tanh` branch (five-motif consistency table in
`DIAGNOSIS.md`).

## Falsifiable predictions

| prediction | threshold |
|---|---|
| zero curvature / zero gain | `K ≡ 1` (exact) and `build_target` bitwise `GF.build_arrays` |
| `c → 0`, `g → 0+` | continuous to 1 (bounded by `exp(g·max|m|)-1`) |
| directed invariants | `K > 0` finite, self-loops removed, stored CSR order preserved, asymmetry retained |
| FFL regime | `alpha = 0`, `gate = 0`, `abs/norm/local = 2.0/0.5/0.2` |
| v9 reference | inline v9 field reproduces the #773 identity kernel stats exactly |
| target | `valid = 6,883`, `motif_edges = 71,310`, `asymmetric_edges > 0` |
| tests | full candidate pytest green + real `world_size=4` gloo smoke |

## Failure handling

Descriptive comparisons (Procrustes vs v9) are recorded, not gated. Implementation faults
return to the affected step; the formula is never re-fit or branched by motif.
