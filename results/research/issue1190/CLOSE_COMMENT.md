## #1190 closeout

- Unified #1188 `pytest_full.txt` and `pytest_v64_full.txt` at
  `80 passed in 62.55s`.
- Added explicit C5 all-zero Forman assertions, an 8-graph truth table
  (`dyad/triangle/C4/K4/star/P4/K2,3/K3,3`), and an end-to-end `F_ij=0`
  asymmetric-triangle `build_target` test.
- Canonical focused result: `16 passed in 4.90s`; target SHA-256
  `2ff0a388...`, digest `b2e1275e...`.
- No training, Stage2/3/4, R2, evaluation, replay, rerank or postprocess.
