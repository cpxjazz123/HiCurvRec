# Issue #1035 U1 CANP — implementation

Five candidates `TIGER_2018_graph{m}_geokernel_u1_canp_rq` copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graph{m}_rq`, a byte-identical shared
`canp.py` (SHA-256 `586e355b…` in all five), per-candidate wrappers, six unit-test
files each, target NPZ + identity JSON, and target-level diagnostics.

## Formula and placement

Constants are the pre-registered shared set `C0=1.0, gamma=0.35, Z=2.5, EPS=1e-12`;
no per-motif constant and no per-motif branch in `canp.py`.

1. `u_{i,k} = ||raw_i[k*8:(k+1)*8]|| / block_scales[k]`
2. `d = c / (||c|| + EPS)`, `s_i = Σ_k d_k u_{i,k}`
3. robust z on valid rows, clipped to `[-Z, Z]`
4. `kappa = ||c|| / (||c|| + C0)`, `p_i = exp(kappa * gamma * z_i)`
5. `A' = D_p A D_p` on the **motif operator before degree normalisation**
6. `S = D'^{-1/2} A' D'^{-1/2}`, `G = S + 0.5 S^2`, zero diagonal
7. SVD32 + standardize, exactly the Phase 1 tail

### Why the placement matters

Applying `D_p` to the raw input graph and then calling a support-based motif
builder is a no-op for m3/wedge/m4 (the builder re-derives support and normalises;
m3's triangle adjacency is support-only). Applying it to the motif operator after
construction but before normalisation is the only placement that keeps the stated
`K_ij = p_i p_j` semantics, preserves constant-potential invariance (a constant `p`
cancels in the normalisation), and still changes the target for variable `p`.
This is recorded in `cancellation_proof.json` and `identity.potential_stage =
"operator_before_normalisation"`.

## Diagnostics (target level)

| candidate | kappa | p_min/median/max | unique p | Procrustes vs Phase 1 |
|---|---:|---|---:|---:|
| m3 | 0.5063 | 0.7159 / 1.0 / 1.5574 | 6,628 | 0.2492 |
| ffl | 0.4935 | 0.6552 / 1.0 / 1.5401 | 6,296 | 0.2362 |
| wedge | 0.5367 | 0.6253 / 1.0 / 1.5993 | 9,819 | 0.3825 |
| m4 | 0.3780 | 0.8978 / 1.0 / 1.3920 | 8,264 | 0.0387 |
| recip | 0.6005 | 0.5913 / 1.0 / 1.6912 | 1,952 | 0.2211 |

All five are non-degenerate, finite, and bounded; `p` is never constant and no
NaN/Inf appears.

## Verification

- zero curvature and `gamma=0`: bitwise equal to the Phase 1 `build_arrays`
  (raw/coords/mu/sd/valid/item_ids/content_digest).
- positive/bounded potentials and kernel, explicit zero diagonal, exact symmetry,
  constant-potential invariance, gradcheck on `c` and `raw`, shared constants,
  no per-candidate branch.
- tests: m3 48, ffl 43, wedge 43, m4 45, recip 42 passed.
- CPU gloo DDP `world_size=4` and single-card CUDA smoke: rc=0 / OK for all five.
- `model/*.py` byte-identical to each Phase 1 baseline.

No training, no Stage2/SID/Stage3/Stage4, no replay. Trainer target wiring is left
for the second segment because this issue is implementation + diagnostics only.
