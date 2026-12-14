# Issue #1190 - v64 8-graph truth table and canonical #1188 logs

## Fixed

- `#1188` now uses one canonical full log for both `pytest_full.txt` and
  `pytest_v64_full.txt`: `80 passed in 62.55s`.
- Added explicit `C5` edge assertions: all Forman curvatures are zero.
- Added an 8-graph truth table for `dyad`, `triangle`, `C4`, `K4`, `star`
  (`K1,4`), `P4`, `K2,3`, and `K3,3`.
- Added an end-to-end `build_target` test for the asymmetric triangle containing
  `F_ij=0`; it asserts nonzero target movement through the full path.
- `test_v64_forman.py` now has 16 tests.

## Verification

| check | result |
|---|---|
| full v64 suite | `80 passed in 62.55s` |
| focused Forman tests | `16 passed in 4.90s` |
| target SHA-256 | `2ff0a388fcbde7f5ec4b86a07eecc558dc6647edb9675f9e6819832fa64803f2` |
| target digest | `b2e1275e895e9c6a010e73f2cf844c985e8a528c67b487dd9d3d98ece2ea70dd` |
| training/eval | not run |

No Stage2/Stage3/Stage4/R2, training, evaluation, replay, rerank or postprocess.
