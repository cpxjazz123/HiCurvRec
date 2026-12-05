# Issue #665 contract — OverlapDampedCurvKernelRQ v2 on directed FFL

## Mechanism (unchanged from #647/#648/#663)

For each motif edge `(u,v)`:

- `A_FFL = W_FFL + W_FFL^T`, with `W_FFL = B ⊙ (B² + B Bᵀ + Bᵀ B)` and diagonal zero (`graphffl.motif_matrix`).
- `phi(u,v) = |N(u) ∩ N(v)| / |N(u) ∪ N(v)|` after clearing self-loops, `phi ∈ [0,1]`.
- Positive-curvature gain: `K_sph = 1 + beta_plus (1 - phi) [0.5 exp(-d_+²/(2σ_c²)) + 0.5 exp(-d_+²/(2σ_f²))]`.
- Negative-curvature gain: the existing two-scale `K_hyp` from `curvdiff_ffl`.
- `K = K_hyp * K_sph`; the symmetric weighted adjacency `A' = A_FFL ⊙ K` (then symmetrized).
- Target is the #498 diffusion target built from `A'`: `G = S + 0.5 S²`, rank-32 SVD, standardization.

`beta_plus` and `beta_minus` come from the frozen FFL `#600` calibration and its gain:
`beta_minus = min(0.8, 2 max(0,-c))`, `beta_plus = gain * max(0,c)`, with
`gain = (zero_log_distortion - adaptive_log_distortion) / zero_log_distortion`.
No tuning for FFL.

## Inputs / shapes / dtype

- `A_FFL`: `(9922, 9922)` scipy CSR, float64, symmetric, zero diagonal.
- calibration `raw`: `(9922, 32)` float64; `curvatures`: `(4,)`; `block_scales`: `(4,)`.
- `phi`, distances, weights: one-dimensional arrays aligned with `A_FFL`'s CSR edge order.
- target arrays: `raw/coords (9922,32)` float32, `mu/sd (32,)` float32, `valid (9922,)` uint8, `item_ids (9922,)` int64.

## Boundary conditions

- `beta=0` returns `A_FFL` exactly (bitwise); no diagonal; no negative/zero edge weights.
- `phi=1` makes the positive factor exactly 1; `phi=0` gives the full two-scale gain.
- zero-node / empty-edge graphs return the input adjacency.
- distances are clamped to avoid underflow; `exp` exponent floor `-50`.
- calibration item mapping must equal the graph item mapping and the frozen 0..N−1 range.

## Paper / official implementation comparison

| Module | Paper | Official implementation | Project choice |
|---|---|---|---|
| motif adjacency | #498 FFL definition | `graphffl.py::ffl_adjacency` | reuse frozen `A_FFL` |
| curvature distance | #550/#553 CurvDiff | `curvdiff_ffl.py` (same math, FFL import) | unchanged |
| kernel | #647 v2 | `riccikernel_m4.py` v2 | unchanged formula, FFL motif only |
| target builder | #498 diffusion target | `graphffl.build_arrays` | mirrored exactly at β=0 |

## Falsifiable prediction

- If H2 is true: Stage3 `R@10` hits > 2,304.
- If H1 is true: hits ≤ 2,304; the m4 gain is motif-specific.
- H3 is rejected if any of `raw/coords/mu/sd/valid/item_ids/content_digest` differs from `graphffl.build_arrays` at β=0.

## Decision

`>=2304` → not worse; `>2304` → positive gain; `<2304` → honest negative for this motif. No tuning, no second seed, no ablation.
