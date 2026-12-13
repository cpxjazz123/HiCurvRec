# Issue #1134 whitebox

- Tree copied from `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`; no
  Phase 1/v51b/v52/v53/v54/v55 result path is written.
- Small graphs: dyad raw `F=2`; triangle `1`; 4-cycle `2`; K4 `0`; normalized
  `Fhat=F/s` checked.
- `s=3.5939072107`; `mean|Fhat|=1`; `t=e^-1=0.3678794412`.
- 235 components; beta `[0.21767963,0.51330762]`; dyad `Fhat=2/s`.
- `L=D-A` symmetric PSD; `L1=0`; `H_t1=1`; `P0=11^T/n`; `P0 H_t=P0`.
- `P0 Z'=P0 Z` max `1.42e-14` after standardisation.
- `beta=0` bitwise Phase 1; zero-Forman gate bitwise Phase 1.
- Target `(9,922,32)`, valid 2,052, rank 32; target SHA `135f99cc...`.
- `model/*.py` 4/4; codebook `(256,256,256)`.
- `formannorm.py` docstring states `F=2-#triangles`, `Fhat=F/mean|F|`,
  `t=e^-1`, `L=D-A`, `P0=11^T/n`; no old `sqrt(d)`/`G^2`/hierarchical target.
- Full tree tests: `74 passed`; no training.
