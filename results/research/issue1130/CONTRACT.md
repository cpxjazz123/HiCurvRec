# Issue #1130 contract - combined Laplacian heat target

## Fixed inputs

- Frozen graph `assets/behavior_graph_2018/forward.npz`; graph SHA
  `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`.
- Phase 1 target `results/research/issue956/graphrecip_k64_base_coords.npz`.
- 2,052 valid items, 235 weak components.
- `A_C` fixed; `d_i=sum_j A_ij`; `L_C=D_C-A_C` (combinatorial Laplacian).
- `H_t^C=exp(-t L_C)`; `t=exp(-mean|kappa|)`.
- `beta_C=mean_{e in C}|kappa_e|/(1+mean_{e in C}|kappa_e|)`.
- `Z'_C=(1-beta_C)Z_C+beta_C H_t^C Z_C`.

## Invariants

- `L_C` symmetric PSD; `L_C 1=0`; `H_t^C 1=1`.
- `P0=11^T/n_C`; `P0 H_t=P0`; `P0 Z'=P0 Z` (<1e-10).
- `beta=0`: `Z'=Z` bitwise.
- Zero-curvature graph: Phase 1 target bitwise.
- rank 32; 235 components; no new parameters; `model/*.py` unchanged.

## Scope

Target construction and unit tests only. No Stage2/SID/Stage3/Stage4/R2,
replay, training, or tuning.
