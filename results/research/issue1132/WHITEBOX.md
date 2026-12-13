# Issue #1132 whitebox

- Tree copied from `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`; no
  Phase 1/v51b/v52/v53/v54 result path is written.
- Forman values: 2-node edge `2`; triangle edges `1`; 4-cycle edges `2`; K4 edges
  `0` (all tested).
- `F=2-#triangles`; 235 components; beta `[0.5,0.7913]`; dyads `beta=2/3`.
- `L=D-A` symmetric PSD; `L1=0`; `H_t1=1`; `P0=11^T/n`; `P0 H_t=P0`.
- `P0 Z'=P0 Z` max `1.07e-14`, including after standardisation.
- `beta=0` bitwise Phase 1; zero-Forman gate bitwise Phase 1.
- Target `(9,922,32)`, valid 2,052, rank 32; target SHA `8924f599...`.
- `model/*.py` 4/4; codebook `(256,256,256)`.
- `formanheat.py` docstring has no old `S_C=`/`D^{1/2}`/`v_C=` formula and
  states `F=2-#triangles`, `L=D-A`, `P0=11^T/n`.
- Tests: v55 `74 passed`; v54 doc cleanup `73 passed`.
- No training/E2E run.
