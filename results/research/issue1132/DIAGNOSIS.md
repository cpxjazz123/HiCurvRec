# Issue #1132 diagnosis

## Prior failure (#1131, v54)

| metric | Phase 1 | v54 |
|---|---:|---:|
| full | 2,136 | 2,013 |
| L1 | 11,604 | 10,605 |
| L2 | 3,732 | 3,286 |
| L3 | 2,788 | 2,588 |
| L2\|L1 | 0.3216 | 0.3099 |
| L3\|L2 | 0.7471 | 0.7876 |

Stage2 collision `0.042028`; occupancy L1 `253/141`, L2 `256/258`, L3 `256/130`.
L1 remained the main failure layer (first-loss `14,167`). Ollivier curvature was
zero on 223/235 components, so only 12 components activated. v55 replaces the
curvature field with augmented Forman `F=2-#triangles`, which is nonzero on all
235 components, while keeping the v54 combinatorial Laplacian, heat kernel, and
single target.

## This stage

Implementation-only checks: known small-graph Forman values, beta range,
uniform `P0`, `P0 Z'=P0 Z`, `beta=0`, zero-Forman gate, target SHA, model/codebook
boundaries. No training or SID/Stage3 was run.
