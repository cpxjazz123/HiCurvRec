# Issue #1036 U1b — CANP on the normalised operator

## Correction
#1035 attributed the m3/wedge/m4 identity to degree-normalisation cancellation. That
was wrong: in general `D'_i = p_i (A p)_i`, not `p_i^2 d_i`. The real cause is the
motif builders binaryising the graph (`triangle_adjacency`, `wedge_adjacency`,
`square_motif_adjacency` set all weights to 1), so `D_p A D_p` loses its weights
before the motif is formed. See `cancellation_proof.json`.

## Delivered mechanism
`p_i` is computed exactly as in #1035 (shared constants `C0=1.0, gamma=0.35,
Z=2.5, EPS=1e-12`). The Phase 1 `motif_matrix` produces the normalised operator
`S`; the kernel is applied there:

`S' = D_p S D_p`, `G' = S' + 0.5 S'^2`, explicit zero diagonal, SVD32, standardize.

`c=0` or `gamma=0` calls the frozen Phase 1 `build_arrays` directly and is bitwise.

## Target diagnostics

| candidate | kappa | p_min / p_max | unique p | S delta nnz | Procrustes vs Phase 1 |
|---|---:|---|---:|---:|---:|
| m3 | 0.5063 | 0.7159 / 1.5574 | 6628 | 146894 | 0.0679 |
| ffl | 0.4935 | 0.6552 / 1.5401 | 6296 | 136034 | 0.0533 |
| wedge | 0.5367 | 0.6253 / 1.5993 | 9819 | 230724 | 0.4353 |
| m4 | 0.3780 | 0.8978 / 1.3920 | 8264 | 786506 | 0.3699 |
| recip | 0.6005 | 0.5913 / 1.6912 | 1952 | 7156 | 1.0336 |

All five have `Procrustes > 1e-3`, different `content_digest`, positive bounded
potentials, and finite targets. `model/*.py` is byte-identical to Phase 1.

## Verification
- tests: m3 50, ffl 45, wedge 45, m4 47, recip 44 passed.
- DDP gloo `world_size=4` and single-card CUDA smoke: rc=0 / OK for all five.
- no training, no Stage2/SID/Stage3/Stage4, no replay.
