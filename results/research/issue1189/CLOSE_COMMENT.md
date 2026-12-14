## #1189 closeout

- Removed the external `curvature=` path from `build_target`; target identity
  always reflects the real `F_ij=4-d_i-d_j+3*T_ij` computation.
- Removed the unused `SECOND_ORDER` constant; only the `GraphTarget` compatibility
  JSON field remains.
- Added real-graph tests: `C5` cycle, `K4` equi-curvature, and an `F=0` triangle
  edge through the full transport path.
- Canonical receipts: full `74 passed in 7.44s`, focused `10 passed in 2.92s`;
  #1186/#1188 paths have no phantom entries.
- No training, Stage2/3/4, R2, evaluation, replay, rerank or postprocess.
