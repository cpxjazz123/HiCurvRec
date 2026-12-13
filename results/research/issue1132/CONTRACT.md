# Issue #1132 contract - Forman heat target

## Fixed inputs

- Frozen graph; graph SHA `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`.
- Phase 1 target `results/research/issue956/graphrecip_k64_base_coords.npz`.
- 2,052 valid items, 235 weak components.
- `A_C` fixed; `L_C=D_C-A_C`; `F_e=2-#triangles(e)` (augmented unit-weight Forman).
- `t=exp(-mean|F|)`; `beta_C=mean_{e in C}|F_e|/(1+mean|F_e|)`.
- `H_t=exp(-tL_C)`; `Z'_C=(1-beta_C)Z_C+beta_C H_t Z_C`.
- `P0=11^T/n_C`.

## Invariants

- `L` symmetric PSD, `L 1=0`; `H 1=1`; `P0 H=P0`.
- `P0 Z'=P0 Z` (<1e-10); `beta=0` bitwise Phase 1.
- Zero-Forman gate loads Phase 1 bitwise.
- rank 32; 235 components; no new parameters; `model/*.py` 4/4.

## Scope

Target construction and unit tests only. No Stage2/SID/Stage3/Stage4/R2,
replay, training, or tuning. v54's stale docstring is cleaned in the same change.
