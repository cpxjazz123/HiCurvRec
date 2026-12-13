Issue #1159 completed. The missing v61 hypothesis artifacts are now in `main`:
`results/research/issue1158/V61_HYPOTHESIS.md` and `.json`, with explicit
normalized curvature cost, fixed `lambda`, baseline Sinkhorn constants, G1-G4,
and zero-flow identity. `STATUS.json`/`VERDICT.md` are consistent with closure.

G1 design fixture passes (`col1=0`, `col2=0`); the v60g negative control remains
`col1=0`, `col2=7,127` / fail. G2/G3/G4 are documented. No Stage2/SID/Stage3/
Stage4/R2 training, evaluation, rerank, or tuning was performed.
