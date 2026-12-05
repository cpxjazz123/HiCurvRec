# Issue #673 contract — SimplicialCurvDiffusionRQ (m3)

## Frozen edge channel

`P_E = G` from `graphm3.motif_matrix(graph)`:
`A = triangle_adjacency(graph)`, `S = D_A^-1/2 A D_A^-1/2`, `G = S + 0.5 S^2`, diagonal zero. This is the frozen #488 target channel.

## 2-simplex channel

- `B = support(A)`; enumerate every 3-clique `σ = {i,j,k}` of `B` once.
- Edge triangle count `t_e = A_e`; `w_T(e) = t_e / max_e t_e` (0 if no edges).
- Face node incidence `H[v,σ] = 0.5 (w_T(v,u1) + w_T(v,u2))` for the two face edges incident to node `v`.
- Face combinatorial curvature `κ_σ = 1 - 3/6 = 0.5` (a face has 3 edges); `W_T = diag(κ_σ)`.
- `P_T = D_v^-1 H W_T D_e^-1 H^T`, `D_v = diag(H W_T 1)`, `D_e = diag(H^T 1)`; zero rows stay zero; diagonal zero; symmetrize.

## Mixture

`λ = clamp(mean_i 2 T_i / (d_i(d_i-1)), 0, 1)` over motif nodes with `d_i > 1`, computed once from the training motif graph. No test feedback, no scan.

`P(λ) = (1-λ) P_E + λ P_T`; symmetrize, remove diagonal. `raw = SVD32(P(λ))`, `coords/mu/sd = standardize(raw, degree_A > 0)`. At λ=0, call `graphm3.build_arrays` directly so all arrays and `content_digest` are bit-identical.

## Boundary / numerical

- Empty face set → `P_T = 0`, `λ=0`.
- Zero denominators → zero row/column, no NaN.
- `H` non-negative; `P_T` non-negative; no self-loop; `λ ∈ [0,1]`.
- target arrays float32; digest scalars identical to graphm3 (no λ in the digest, preserving λ=0 equality).

## Paper / implementation choice

No external paper defines this exact expert. The issue defines the 2-simplex construction and the `D_v^-1 H W_T D_e^-1 H^T` normalized face walk; this project implements that formula directly, with the frozen #488 edge channel as the λ=0 limit.

## Decision

`≥2,397` → m3 expert passes; `<2,397` → record failure and continue with another m3 expert, not another motif. No tuning, no repeat seed, no ablation.
