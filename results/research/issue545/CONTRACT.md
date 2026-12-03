# Issue #545 contract — CurvDiffEmbedRQ

## Targeted root cause and causal path
- **Root cause (RC1):** the frozen target is `Y⁰ = standardize(SVD₃₂(G))`, a linear Euclidean
  truncation of the full-spectrum, rank-in-the-thousands motif-diffusion matrix
  `G = S + 0.5 S²`. The 32-d target therefore preserves full-spectrum distances only
  approximately; the RQ-VAE can at best learn this distorted target.
- **Causal path:** exact full-spectrum distances → adaptive constant-curvature product-manifold
  embedding `Y*` → column-standardized coordinates `coords` → unchanged Euclidean RQ-VAE readout
  (`q1+q2+q3`, L3 Sinkhorn, Huber target loss) → SID → unchanged Stage3 T5.
- **Falsifiable predictions:**
  1. `max_k |c_k*| > 0.02` (curvature is geometry-driven, not frozen at zero).
  2. On a held-out pair bank, log distortion and mean relative error of `γD_c` versus exact
     `d_diff` are **strictly lower** than the frozen Euclidean SVD32 target
     (`standardize(SVD32(G))`, `c ≡ 0`), in the raw tangent frame and in the final standardized
     frame.
  3. Stage3 hits `> 2,468` on the same 24,772 test rows.
- **Decision metrics:** the three numbers above; the offline gate must pass before Stage2.
  Stage3 `test_R@10` (hits out of 24,772) is the formal mechanism verdict.

### Amendment 2026-12-03 (before the target build and Stage2)
The issue's gate names the **Euclidean rank-32 SVD target (`c ≡ 0`)** as the comparison and asks
for a zero-curvature control as supporting evidence.  The issue's C4 additionally asks to
**record** a `c = 0` stress refinement.  The first draft of this contract promoted that record to a
second mandatory gate (adaptive must also beat the refined c=0 fit on the mean metrics).  That was
stricter than the issue; it is corrected here to the issue's literal gate.  The refined c=0 control
is still run and its outcome is reported in full (including the cases where it wins), but it is a
diagnostic, not a gate.  This amendment was made before any Stage2/Stage3 run and after the
offline geometry diagnostic only.

## Mechanism (frozen formulas)

### Input
Frozen 2018 training item graph `assets/behavior_graph_2018/undirected.npz`
(sha256 `21307d05…`, item mapping `d425d664…`, metadata `7b6ccc7f…`, train parquet `813b24be…`).
Unit-weight symmetric adjacency `A`; triangle adjacency `A_tri = (A²) ∘ A`, diagonal 0;
triangle degree `d_i = Σ_j A_tri[i,j]`; `S = D^{-1/2} A_tri D^{-1/2}`;
`G = S + 0.5 S²`, diagonal removed. Valid nodes `V = {i : d_i > 0}` (7,852 nodes,
coverage 0.7913727071155009). Everything is computed exactly from `G`; no behaviour pairs,
no plain full-graph diffusion, no validation/test interaction.

### Initialization (zero curvature)
`Y⁰ = standardize(SVD₃₂(G))` (`UΣ`, deterministic sign rule of `graphcoord.truncated_svd`,
seed 42) — bitwise the frozen graphm3 `coords`. Split the 32 columns into four blocks of 8:
`y_u = (y_u^(1),…,y_u^(4))`, `y_u^(k) ∈ ℝ⁸`. Block scale
`s_k = sqrt(mean_{u∈V} ||y_u^(k)||²)` (global RMS, one scalar per block).
Curvatures are `c_k = c_max tanh(α_k)`, `c_max = 1.0`, `α = 0` initially (so `c = 0` exactly,
no hard-coded sign).

### Exponential map (block-local, `r = ||v||`, `s = sqrt(|c|)`)
- `c < -ε`: `exp₀^c(v) = tanh(s r)/(s r) · v`;
- `|c| ≤ ε`: `exp₀^c(v) = (1 + c r²/3) v` (second-order branch, `ε = 10^-5`);
- `c > ε`: `r_eff = r / (1 + (s r / β)^4)^{1/4}`, `β = 0.70`,
  `exp₀^c(v) = tan(s r_eff)/(s r) · v`.

The positive branch's `r_eff` is the issue's anti-antipodal guard: it makes
`||p|| ≤ tan(β)/s` and the Möbius denominator bounded away from zero. Consequence recorded here:
the exact origin-preserving identity `d_c(0, exp₀^c(v)) = ||v||` holds for the negative branch and
for the positive branch only while the guard is inert (`s r ≪ β`); beyond that the guard trades
radial exactness for boundedness. Tests assert the identity exactly for `c ≤ 0` and to `1e-6`
for `c > 0` with `s r ≤ 0.05`, and assert boundedness/no-NaN at extreme radii.

### Möbius difference and distance
For `p_u, p_v` in the same block:
`w = (-p_u) ⊕_c p_v` with
`x ⊕_c y = ((1 - 2c⟨x,y⟩ - c||y||²)x + (1 + c||x||²)y) / (1 - 2c⟨x,y⟩ + c²||x||²||y||²)`;
for `|c| ≤ ε`, `w = p_v - p_u`.  (This is the standard Poincaré gyrogroup law continued
analytically to `c > 0`; an earlier draft of this file had the `x²`/`y²` coefficients
swapped, corrected 2026-12-03 before any target or training run.)
`d_c(p_u,p_v) =`
- `c < -ε`: `atanh(clamp(s||w||, max=1-10^-5))/s`;
- `|c| ≤ ε`: `||w||(1 - c||w||²/3)`;
- `c > ε`: `atan(s||w||)/s`.

Total `D_c(u,v) = sqrt(Σ_k d_{c_k}²(p_u^(k), p_v^(k)) + 10^-12)`.
`c=0` gives exactly `||ỹ_u - ỹ_v||₂` and `c→0` is C¹ continuous in `c`.

### Exact full-spectrum target and pairs
`d_diff(u,v) = sqrt(||G_u||² + ||G_v||² - 2⟨G_u,G_v⟩ + 10^-12)`, computed stably as
`||G_u - G_v||₂` on sparse rows (no cancellation, no rank truncation).
Deterministic pair bank (`seed = 42`, `PAIRS = 131,072`): 50% local pairs sampled without
replacement from the upper triangle of `G` (`G_uv > 0`), 50% uniform valid-node pairs `u ≠ v`.
Pairs with `d_diff ≤ 10^-9` are dropped (log undefined). A fixed permutation splits 20% held-out,
80% fit.

### Objective and deterministic fit
`γ = exp(log γ) > 0`;
`L(Y, α, log γ) = mean_{(u,v)} Huber_{δ=0.2}( log(γ D_c(u,v) / d_diff(u,v)) ) + 10^-3 · mean_{u∈V}(Y_u - Y⁰_u)²`.
The log-ratio makes over/under-estimation symmetric; the anchor prevents global drift and keeps
the c=0 start on the principal-spectrum alignment. Optimizer: Adam, `lr = 10^-2`,
`STEPS = 3,000`, float64, deterministic seed 42; no early stopping, no hyperparameter search,
no seed sweep. All constants live in `curvdiff.py`.

### Output
`Y* ∈ ℝ^{N×32}` (tangent coordinates, masked rows zero). The target stores
`raw = Y*`, `coords = (Y*[V]-μ)/σ` (column z-score over `V`, masked rows zero), `mu`, `sd`,
`valid`, `item_ids`; the schema is byte-compatible with `graphcoord.GraphTarget`
(`genrec.issue488.motif_tri_coords/1` keys). Extra audit keys: `c0..c3`, `log_gamma`,
`log_distortion`, `relative_error`, `spearman_local`, `spearman_global`.
File sha256 is bound in `curvdiff.TARGET_SHA256` and checked by the trainer before loading.
`c ≡ 0, 0 steps, λ=0` reproduces the graphm3 `coords` bitwise (float32 rounding only).

## Shapes / dtypes / boundary conditions
| object | shape | dtype |
|---|---|---|
| `G`, `S` | `(9922, 9922)` CSR | float64 |
| `Y⁰`, `Y*`, `coords` | `(9922, 32)` | float64 (file float32) |
| `α`, `c`, `s_k`, `log γ` | `(4,)` / scalars | float64 |
| pair arrays `u,v,d_diff` | `(P,)` | int64 / float64 |

Boundaries: empty valid set → error; zero block norm → `exp` factor 1; `d_diff=0` pairs dropped;
`||w||` clamped only in `atanh`; positive-curvature denominator bounded by the guard
(`c|p|² ≤ tan²β < 1`); non-finite parameters → error; masked rows exactly zero.

## Tolerances
- zero-curvature output vs graphm3 `coords`: `≤ 1e-6` (float64 path).
- C¹ at `|c| = ε`: relative distance difference `≤ 1e-6`.
- reference (independent law-of-cosines) vs production Möbius distance: `≤ 1e-9` relative.
- origin identity: exact (`≤ 1e-12`) for `c ≤ 0`; `≤ 1e-6` for `c > 0`, `s r ≤ 0.05`.
- symmetry: `≤ 1e-12`; triangle inequality: `≤ 1e-9` on random points.

## Paper / official-implementation comparison
| module | paper / source | official implementation | this project |
|---|---|---|---|
| product of constant-curvature spaces | Gu et al., *Mixed-curvature VAE*, ICLR 2019 | product manifold with per-component curvature; wrapped normal | deterministic 4×8 blocks, free signed `c_k`, no probabilistic prior |
| Poincaré-ball exponential / Möbius addition | Nickel & Kiela, NeurIPS 2017; Ganea et al., ICLR 2018 | `exp₀(v)=tanh(√c‖v‖)v/(√c‖v‖)`; `x⊕_c y` formula | same for `c<0`; exact inverse distance `atanh(s‖w‖)/s` (no factor 2) |
| spherical exponential / stereographic distance | Ganea et al., ICLR 2018; Gu et al. 2019 | `exp₀(v)=tan(s‖v‖)v/(s‖v‖)`; `atan(s‖w‖)/s` | adds the issue's `r_eff` anti-antipodal guard; identical in the inert limit |
| stress / metric embedding | Kruskal 1964 (stress majorization) | pairwise distance fitting | log-ratio Huber + weak anchor, Adam, fixed budget |
| target graph | #488 `graphm3` | `G = S + 0.5S²` | same `G` and same valid mask, no re-derivation |

## Independent reference implementation
`curvdiff_reference.py` computes the same distances by the **law of cosines** in the ambient
ball/sphere, using only radial distances and the angle between `p_u` and `p_v`:
hyperbolic `cosh(d/R)=cosh(r_u/R)cosh(r_v/R)-sinh(r_u/R)sinh(r_v/R)cosθ`; spherical
`cos(d/R)=cos(r_u/R)cos(r_v/R)+sin(r_u/R)sin(r_v/R)cosθ`. It never imports the production module
or `torch`, and it does not use Möbius addition. Agreement is required to `1e-9` relative.
