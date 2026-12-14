# Issue #1189 - v64 build-target bypass removal and receipt alignment

## Fixed

- `v64_target.build_target()` has no external `curvature` override; the target
  identity and digest are always derived from the real computed
  `F_ij=4-d_i-d_j+3*T_ij`.
- The unused `SECOND_ORDER` constant is absent; the target container retains
  only the compatibility JSON field required by `GraphTarget`.
- Real-graph tests cover a cycle (`C5`, zero triangles), `K4` (equi-curvature
  triangles), and triangles containing an `F_ij=0` edge; these use the full
  `build_target`/transport path, not a supplied curvature matrix.
- #1188/#1189 receipts use the canonical `.txt` logs: full `74 passed in 7.44s`,
  focused `10 passed in 2.92s`.
- #1186 receipts contain no missing paths.

## Verification

| check | result |
|---|---|
| full v64 suite | `74 passed in 7.44s` |
| focused Forman tests | `10 passed in 2.92s` |
| target SHA-256 | `2ff0a388fcbde7f5ec4b86a07eecc558dc6647edb9675f9e6819832fa64803f2` |
| target digest | `b2e1275e895e9c6a010e73f2cf844c985e8a528c67b487dd9d3d98ece2ea70dd` |
| training/eval | not run |

No Stage2/Stage3/Stage4/R2, training, evaluation, replay, rerank or postprocess.
